use super::*;
use architectura_core::{
    ChoiceKinds, DeterminismClass, FidelityReasons, ObservableFacets, SemanticFidelity,
};

/// An exact `mmx.asem` route. #NM/#UD (CR0.TS/EM) and a pending unmasked x87
/// exception (#MF) are delivered before the instruction and are not modeled.
pub(super) const MMX_EXACT: SemanticFidelity =
    SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic)
        .with_reasons(FidelityReasons::MISSING_FAULT_DETAIL);

/// 3DNow! floating point: exact per the AMD numeric-range tables, with the
/// "undefined" table entries (unsupported operands) as unspecified choices.
pub(super) const TDNOW_FP: SemanticFidelity =
    SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::ArchitecturalChoice)
        .with_choice_kinds(ChoiceKinds::UNSPECIFIED)
        .with_reasons(FidelityReasons::MISSING_FAULT_DETAIL);

/// PAVEB: Cyrix M2 hardware before v1.3 averages signed bytes (Application
/// Note 108), a machine-profile implementation-defined choice.
const PAVEB: SemanticFidelity = SemanticFidelity::exact(
    ObservableFacets::ALL,
    DeterminismClass::ImplementationDefined,
)
.with_choice_kinds(ChoiceKinds::IMPLEMENTATION_DEFINED)
.with_reasons(FidelityReasons::MISSING_FAULT_DETAIL);

// The legacy MMX profile rows with no shared XMM program (`mmx.asem`).
// Append only: indices are stable identities.
pub(super) const ENTRIES: &[SemEntry] = &[
    // Cyrix EMMI (Application Note 108). The #UD of CCR7.EMMI = 0 is a
    // processor-configuration fault and is not modeled.
    SemEntry::native("PADDSIW").fidelity(MMX_EXACT),
    SemEntry::native("PSUBSIW").fidelity(MMX_EXACT),
    SemEntry::native("PMULHRIW").fidelity(MMX_EXACT),
    // Cyrix `0F 59` PMULHRW (bits 30..15 of a*b + 4000h), distinct from the
    // 3DNow! `0F 0F /r B7` PMULHRW row; the decoder routes by encoding.
    SemEntry::native("PMULHRW_CYRIX").fidelity(MMX_EXACT),
    SemEntry::native("PAVEB").fidelity(PAVEB),
    SemEntry::native("PMAGW").fidelity(MMX_EXACT),
    SemEntry::native("PDISTIB").fidelity(MMX_EXACT),
    SemEntry::native("PMACHRIW").fidelity(MMX_EXACT),
    SemEntry::native("PMVZB").fidelity(MMX_EXACT),
    SemEntry::native("PMVNZB").fidelity(MMX_EXACT),
    SemEntry::native("PMVLZB").fidelity(MMX_EXACT),
    SemEntry::native("PMVGEZB").fidelity(MMX_EXACT),
    // 3DNow! reciprocal / reciprocal-square-root estimates and their
    // Newton-Raphson steps: implementation-defined opaque numeric boundaries
    // authored in `semantics/x86/mmx.asem`.
    SemEntry::native("PFRCP"),
    SemEntry::native("PFRSQRT"),
    SemEntry::native("PFRCPIT1"),
    SemEntry::native("PFRSQIT1"),
    SemEntry::native("PFRCPIT2"),
    SemEntry::native("PFRCPV"),
    SemEntry::native("PFRSQRTV"),
];
