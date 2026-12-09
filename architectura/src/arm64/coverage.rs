//! Reviewed fidelity rules for built-in AArch64 decoder routes.

use architectura_core::{
    program_coverage_features, ChoiceKinds, CoverageLabel, FidelityReasons, Pattern,
    ProgramCoverageFeatures, SemEntry, SemanticCoverage, SemanticFidelity,
};

fn modeled_scalable(mnemonic: &str) -> bool {
    if crate::arm64::scalable::prototype_for(mnemonic).is_some() {
        return true;
    }
    matches!(
        mnemonic,
        "ADDQP"
            | "ADDSUBP"
            | "LUTI6"
            | "FCVTZSN"
            | "FCVTZUN"
            | "SMSTART"
            | "SMSTOP"
            | "SUBR"
            | "SDIVR"
            | "UDIVR"
            | "CNOT"
            | "NOT"
            | "UXTW"
            | "PTRUE"
            | "PTRUES"
            | "PFALSE"
            | "SETFFR"
            | "RDFFR"
            | "RDFFRS"
            | "WRFFR"
            | "RDVL"
            | "RDSVL"
            | "ADDVL"
            | "ADDPL"
    )
}
fn modeled_fp_bits(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "FRINTN"
            | "FRINTA"
            | "FRINTP"
            | "FRINTM"
            | "FRINTZ"
            | "FRINTI"
            | "FRINTX"
            | "FRINT32X"
            | "FRINT32Z"
            | "FRINT64X"
            | "FRINT64Z"
            | "FJCVTZS"
            | "FCMP"
            | "FCMPE"
            | "FCCMP"
            | "FCCMPE"
            | "FCMEQ"
            | "FCMGT"
            | "FCMGE"
            | "FCMLT"
            | "FCMLE"
            | "FACGE"
            | "FACGT"
            | "FMIN"
            | "FMAX"
            | "FMINNM"
            | "FMAXNM"
            | "FMINP"
            | "FMAXP"
            | "FMINNMP"
            | "FMAXNMP"
            | "FMINV"
            | "FMAXV"
            | "FMINNMV"
            | "FMAXNMV"
    )
}

fn structured_transfer(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "LD1"
            | "LD2"
            | "LD3"
            | "LD4"
            | "LD1R"
            | "LD2R"
            | "LD3R"
            | "LD4R"
            | "ST1"
            | "ST2"
            | "ST3"
            | "ST4"
    )
}

/// True when an AArch64 program has a compositional value path plus a
/// deliberately narrow opaque boundary for guest state or exceptions.
///
/// Coverage export uses this independent architecture-owned declaration to
/// distinguish a mixed modeled program from a whole-row opaque implementation.
#[must_use]
pub fn modeled_with_opaque_boundary(mnemonic: &str) -> bool {
    crate::arm64::programs::program_for(mnemonic)
        .map(program_coverage_features)
        .is_some_and(|features| {
            (crate::arm64::ordinary_memory::address_form(mnemonic).is_some()
                || crate::arm64::unprivileged::applies_to(mnemonic)
                || structured_transfer(mnemonic)
                || features.floating_point
                || modeled_scalable(mnemonic)
                || modeled_fp_bits(mnemonic)
                || matches!(
                    mnemonic,
                    "FRECPX" | "FRECPE" | "FRSQRTE" | "FABS" | "FNEG" | "CHKFEAT"
                ))
                && features.opaque_boundary
        })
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

/// Resolve the reviewed fidelity carried by one built-in AArch64 lift route.
#[must_use]
pub fn audited_fidelity(entry: &SemEntry) -> SemanticFidelity {
    if entry.fidelity.coverage != SemanticCoverage::Unknown {
        return entry.fidelity;
    }

    let architecture_program = crate::arm64::programs::program_for(entry.mnemonic);
    let program = architecture_program.or(entry.program);
    let features = program.map(program_coverage_features);
    if crate::arm64::apple::system::is_mnemonic(entry.mnemonic) {
        return reviewed_claim(
            CoverageLabel::Partial,
            FidelityReasons::OPAQUE_PRIMITIVE
                .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
                .union(FidelityReasons::MISSING_FAULT_DETAIL)
                .union(FidelityReasons::MISSING_ORDERING_DETAIL),
            features,
        );
    }
    if structured_transfer(entry.mnemonic) {
        // Guest bindings resolve the pre-access checks from effective control
        // state. Per-access tag checks and exception entry still need the
        // guest's translation and exception policies.
        return reviewed_claim(
            CoverageLabel::Partial,
            FidelityReasons::MISSING_ARCHITECTURAL_STATE
                .union(FidelityReasons::MISSING_FAULT_DETAIL),
            features,
        );
    }
    if let Some(features) = features {
        if crate::arm64::unprivileged::applies_to(entry.mnemonic) {
            return reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE
                    .union(FidelityReasons::MISSING_FAULT_DETAIL),
                Some(features),
            );
        }
        if crate::arm64::ordinary_memory::address_form(entry.mnemonic).is_some() {
            // Typed transfers carry values and order. The guest supplies
            // translation, tag checks, LORegion scope and exception delivery.
            let mut claim = reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE
                    .union(FidelityReasons::MISSING_FAULT_DETAIL),
                Some(features),
            );
            if matches!(
                entry.mnemonic,
                "LDR"
                    | "LDRB"
                    | "LDRH"
                    | "LDRSB"
                    | "LDRSH"
                    | "LDRSW"
                    | "STR"
                    | "STRB"
                    | "STRH"
                    | "LDP"
                    | "LDNP"
                    | "LDPSW"
                    | "STP"
                    | "STNP"
                    | "STLR"
                    | "LDAPR"
            ) {
                claim = claim.with_choice_kinds(
                    ChoiceKinds::CONSTRAINED_UNPREDICTABLE.union(ChoiceKinds::UNSPECIFIED),
                );
                claim.determinism = architectura_core::DeterminismClass::ArchitecturalChoice;
            }
            return claim;
        }
        if modeled_scalable(entry.mnemonic) {
            if let Some(program) = crate::arm64::scalable::prototype_for(entry.mnemonic) {
                return crate::arm64::sve_integer::program_fidelity(program);
            }
            let mut claim = reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE
                    .union(FidelityReasons::MISSING_FAULT_DETAIL),
                Some(features),
            );
            claim.facets = claim
                .facets
                .union(architectura_core::ObservableFacets::REGISTERS);
            if matches!(entry.mnemonic, "PTRUES" | "RDFFRS") {
                claim.facets = claim
                    .facets
                    .union(architectura_core::ObservableFacets::FLAGS);
            }
            if matches!(
                entry.mnemonic,
                "PTRUE" | "PTRUES" | "PFALSE" | "SETFFR" | "RDFFR" | "RDFFRS" | "WRFFR"
            ) {
                claim.determinism = architectura_core::DeterminismClass::ArchitecturalChoice;
            }
            return match entry.mnemonic {
                "SMSTART" | "SMSTOP" => crate::arm64::sme::fidelity(entry.mnemonic),
                "SUBR" | "SDIVR" | "UDIVR" | "CNOT" | "NOT" | "UXTW" => {
                    crate::arm64::sve_integer::fidelity()
                }
                "WRFFR" => claim.with_choice_kinds(
                    ChoiceKinds::CONSTRAINED_UNPREDICTABLE.union(ChoiceKinds::UNSPECIFIED),
                ),
                "PTRUE" | "PTRUES" | "PFALSE" | "SETFFR" | "RDFFR" | "RDFFRS" => {
                    claim.with_choice_kinds(ChoiceKinds::CONSTRAINED_UNPREDICTABLE)
                }
                _ => claim,
            };
        }
        if matches!(entry.mnemonic, "FABS" | "FNEG" | "CHKFEAT") && features.opaque_boundary {
            return reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE,
                Some(features),
            );
        }
        // A compositional FP value path can carry a narrow structured marker
        // solely for cumulative FPSR/trap detail. Classify that mixed program
        // as partial FP semantics, not as an entirely opaque instruction.
        // The integer reciprocal programs also model ordinary cumulative flags;
        // guest trapping and accumulation policy remain an explicit boundary.
        if features.floating_point
            || modeled_fp_bits(entry.mnemonic)
            || (matches!(entry.mnemonic, "FRECPX" | "FRECPE" | "FRSQRTE")
                && features.opaque_boundary)
        {
            return reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE.union(
                    if modeled_fp_bits(entry.mnemonic)
                        || matches!(
                            entry.mnemonic,
                            "FRECPX" | "FRECPE" | "FRSQRTE" | "FRECPS" | "FRSQRTS"
                        )
                    {
                        FidelityReasons::MISSING_FAULT_DETAIL
                    } else {
                        FidelityReasons::MISSING_FLAG_DETAIL
                    },
                ),
                Some(features),
            );
        }
        if features.opaque_boundary {
            return reviewed_claim(
                CoverageLabel::Opaque,
                FidelityReasons::OPAQUE_PRIMITIVE,
                Some(features),
            );
        }
        if features.incomplete {
            return reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::RESOURCE_BOUNDARY,
                Some(features),
            );
        }
    }

    if entry.mnemonic == "UDF" {
        // The typed undefined terminal and restart class are modeled. Guest
        // exception routing and ESR/ELR/SPSR updates need an architecture adapter.
        return reviewed_claim(
            CoverageLabel::Partial,
            FidelityReasons::MISSING_ARCHITECTURAL_STATE
                .union(FidelityReasons::MISSING_FAULT_DETAIL),
            features,
        );
    }

    // The complete RCpc3 overlap alternatives are explicit choices. SP
    // alignment, tag/address checks and complete exception delivery still
    // require architecture state beyond the modeled transfer and fault kind.
    if matches!(entry.mnemonic, "STILP" | "LDIAPP") {
        return reviewed_claim(
            CoverageLabel::Partial,
            FidelityReasons::MISSING_ARCHITECTURAL_STATE
                .union(FidelityReasons::MISSING_FAULT_DETAIL),
            features,
        )
        .with_choice_kinds(ChoiceKinds::CONSTRAINED_UNPREDICTABLE.union(ChoiceKinds::UNSPECIFIED));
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

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{DeterminismClass, ObservableFacets};

    fn entry(mnemonic: &str) -> &'static SemEntry {
        crate::arm64::ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == mnemonic)
            .expect("reviewed AArch64 mnemonic")
    }

    #[test]
    fn rcpc3_declares_overlap_choices_and_guest_memory_dependencies() {
        for mnemonic in ["STLR", "LDAPR"] {
            let claim = audited_fidelity(entry(mnemonic));
            assert_eq!(claim.coverage, SemanticCoverage::MixedPartial);
            assert_eq!(
                claim.reasons,
                FidelityReasons::MISSING_FAULT_DETAIL
                    .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
                    .union(FidelityReasons::OPAQUE_PRIMITIVE)
            );
            assert!(claim
                .choice_kinds
                .contains(ChoiceKinds::CONSTRAINED_UNPREDICTABLE));
            assert!(claim.choice_kinds.contains(ChoiceKinds::UNSPECIFIED));
            claim.validate().unwrap();
        }
        for mnemonic in ["STLRB", "STLRH", "LDAPRB", "LDAPRH"] {
            assert!(audited_fidelity(entry(mnemonic)).choice_kinds.is_empty());
        }
    }

    #[test]
    fn stateful_hint_and_synchronization_instructions_are_not_exact_noops() {
        for mnemonic in ["YIELD", "WFE", "WFI", "SEV", "SEVL", "ESB", "PSB", "CSDB"] {
            let entry = entry(mnemonic);
            assert_eq!(entry.pattern, Pattern::Opaque, "{mnemonic}");
            assert_eq!(
                audited_fidelity(entry).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }
    }

    #[test]
    fn representative_rules_are_conservative_and_non_unknown() {
        let cases = [
            ("ADD", SemanticCoverage::Exact),
            ("FADD", SemanticCoverage::MixedPartial),
            ("FMULX", SemanticCoverage::MixedPartial),
            ("FMLA", SemanticCoverage::MixedPartial),
            ("FRINTI", SemanticCoverage::MixedPartial),
            ("FCVTL", SemanticCoverage::MixedPartial),
            ("FCVTL2", SemanticCoverage::MixedPartial),
            ("FCVTN", SemanticCoverage::MixedPartial),
            ("FCVTN2", SemanticCoverage::MixedPartial),
            ("FCVTXN", SemanticCoverage::MixedPartial),
            ("FCVTXN2", SemanticCoverage::MixedPartial),
            ("FCCMP", SemanticCoverage::MixedPartial),
            ("FRINT32X", SemanticCoverage::MixedPartial),
            ("FJCVTZS", SemanticCoverage::MixedPartial),
            ("SQADD", SemanticCoverage::Exact),
            ("SQDMULH", SemanticCoverage::Exact),
            ("SQRDMULH", SemanticCoverage::Exact),
            ("SQRDMLAH", SemanticCoverage::Exact),
            ("SQRDMLSH", SemanticCoverage::Exact),
            ("SQDMULL", SemanticCoverage::Exact),
            ("SQDMULL2", SemanticCoverage::Exact),
            ("SQDMLAL", SemanticCoverage::Exact),
            ("SQDMLAL2", SemanticCoverage::Exact),
            ("SQDMLSL", SemanticCoverage::Exact),
            ("SQDMLSL2", SemanticCoverage::Exact),
            ("TBL", SemanticCoverage::Exact),
            ("TBX", SemanticCoverage::Exact),
            ("STP", SemanticCoverage::MixedPartial),
            ("STLR", SemanticCoverage::MixedPartial),
            ("LDAPR", SemanticCoverage::MixedPartial),
            ("LDAPUR", SemanticCoverage::MixedPartial),
            ("STLUR", SemanticCoverage::MixedPartial),
            ("LDAPURSB", SemanticCoverage::MixedPartial),
            ("STLURH", SemanticCoverage::MixedPartial),
            ("MRS", SemanticCoverage::OpaqueDataflow),
            ("UBFM", SemanticCoverage::Exact),
            ("SBFM", SemanticCoverage::Exact),
            ("BFM", SemanticCoverage::Exact),
        ];
        for (mnemonic, expected) in cases {
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                expected,
                "{mnemonic}"
            );
        }
    }

    #[test]
    fn every_built_in_row_has_a_reviewed_coverage_claim() {
        for entry in crate::arm64::ARM64_SEMANTICS {
            assert_ne!(
                audited_fidelity(entry).coverage,
                SemanticCoverage::Unknown,
                "{}",
                entry.mnemonic
            );
        }
    }

    #[test]
    fn opaque_descriptor_metadata_survives_row_classification() {
        let prefetch = audited_fidelity(entry("PRFM"));
        assert_eq!(prefetch.determinism, DeterminismClass::Deterministic);
        for facet in [
            ObservableFacets::EXTERNAL,
            ObservableFacets::MEMORY,
            ObservableFacets::ORDERING,
            ObservableFacets::FAULTS,
        ] {
            assert!(prefetch.facets.contains(facet));
        }
        assert!(prefetch.reasons.contains(FidelityReasons::OPAQUE_PRIMITIVE));

        let system_read = audited_fidelity(entry("MRS"));
        assert_eq!(system_read.determinism, DeterminismClass::Unknown);
        assert!(system_read.facets.contains(ObservableFacets::EXTERNAL));
        assert!(system_read.facets.contains(ObservableFacets::ORDERING));
        assert!(system_read
            .reasons
            .contains(FidelityReasons::MISSING_ARCHITECTURAL_STATE));
    }
}
