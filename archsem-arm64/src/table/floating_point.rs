use super::*;

pub(super) const RECIPROCAL_ENTRIES: &[SemEntry] = &[
    SemEntry::native("FRECPX"),
    SemEntry::native("FRECPS"),
    SemEntry::native("FRSQRTS"),
    SemEntry::native("FRECPE"),
    SemEntry::native("FRSQRTE"),
];

pub(super) const BASE_ENTRIES: &[SemEntry] = &[
    // ── scalar & vector floating point ──
    // No neutral float BinOp exists, so scalar FP arithmetic is emitted native
    // and resolved by the L3/emitter FP path; conversions, compares and FMA are
    // native by definition.
    SemEntry::native("FADD"),
    SemEntry::native("FSUB"),
    SemEntry::native("FMUL"),
    SemEntry::native("FDIV"),
    SemEntry::native("FMIN"),
    SemEntry::native("FMAX"),
    SemEntry::native("FNEG"),
    SemEntry::native("FABS"),
    SemEntry::native("FSQRT"),
    SemEntry::native("FMADD"),
    SemEntry::native("FMSUB"),
    SemEntry::native("FNMADD"),
    SemEntry::native("FNMSUB"),
    SemEntry::native("FCVT"),
    SemEntry::native("FRINTN"),
    SemEntry::native("SCVTF"),
    SemEntry::native("UCVTF"),
    SemEntry::native("FCVTZS"),
    SemEntry::native("FCVTZU"),
    SemEntry::native("FCMP"),
    SemEntry::native("FCMPE"),
    SemEntry::sem("FCSEL", Pattern::CondSelect, OpKind::None, F::None),
];

pub(super) const SCALAR_EXTENSION_ENTRIES: &[SemEntry] = &[
    // Appended to retain the numeric identity of every existing table row.
    SemEntry::native("FMOV"),
    SemEntry::native("FRINTA"),
    SemEntry::native("FRINTI"),
    SemEntry::native("FRINTX"),
    SemEntry::native("FRINT32X"),
    SemEntry::native("FRINT32Z"),
    SemEntry::native("FRINT64X"),
    SemEntry::native("FRINT64Z"),
    SemEntry::native("FCVTAS"),
    SemEntry::native("FCVTAU"),
    SemEntry::native("FCVTNS"),
    SemEntry::native("FCVTNU"),
    SemEntry::native("FCVTMS"),
    SemEntry::native("FCVTMU"),
    SemEntry::native("FCVTPS"),
    SemEntry::native("FCVTPU"),
    SemEntry::native("FCCMP"),
    SemEntry::native("FCCMPE"),
    SemEntry::native("FJCVTZS"),
];

pub(super) const SIMD_EXTENSION_ENTRIES: &[SemEntry] = &[
    // Deterministic fixed-width Advanced SIMD FP completion. Keep append-only:
    // `program_for` shadows each row, while scalable forms remain rejected by
    // the decoder profile gate before these programs can be selected.
    SemEntry::native("FMULX"),
    SemEntry::native("FCVTL"),
    SemEntry::native("FCVTL2"),
    SemEntry::native("FCVTN"),
    SemEntry::native("FCVTN2"),
    SemEntry::native("FCVTXN"),
    SemEntry::native("FCVTXN2"),
];

pub(super) const MULTIPLY_NEGATE_ENTRIES: &[SemEntry] = &[SemEntry::native("FNMUL")];
