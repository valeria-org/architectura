use super::*;

pub(super) const DOT_PRODUCT_ENTRIES: &[SemEntry] =
    &[SemEntry::native("SDOT"), SemEntry::native("UDOT")];

pub(super) const I8MM_ENTRIES: &[SemEntry] = &[
    SemEntry::native("USDOT"),
    SemEntry::native("SUDOT"),
    SemEntry::native("SMMLA"),
    SemEntry::native("UMMLA"),
    SemEntry::native("USMMLA"),
];

pub(super) const BASE_ENTRIES: &[SemEntry] = &[
    // ── NEON integer (all L3 vector; scalar-duplicate mnemonics elided) ──
    SemEntry::native("MLA"),
    SemEntry::native("MLS"),
    SemEntry::native("SHL"),
    SemEntry::native("SSHR"),
    SemEntry::native("USHR"),
    SemEntry::native("USHL"),
    SemEntry::native("SSHL"),
    SemEntry::native("CMEQ"),
    SemEntry::native("CMGT"),
    SemEntry::native("CMGE"),
    SemEntry::native("CMTST"),
    SemEntry::native("CMHI"),
    SemEntry::native("CMHS"),
    SemEntry::native("CMLT"),
    SemEntry::native("CMLE"),
    SemEntry::native("REV64"),
    SemEntry::native("REV32"),
    SemEntry::native("REV16"),
    SemEntry::native("UZP1"),
    SemEntry::native("UZP2"),
    SemEntry::native("TRN1"),
    SemEntry::native("TRN2"),
    SemEntry::native("ZIP2"),
    SemEntry::native("EXT"),
    SemEntry::native("SXTL"),
    SemEntry::native("UXTL"),
    SemEntry::native("SMOV"),
    SemEntry::native("UMOV"),
    SemEntry::native("DUP"),
    SemEntry::native("MOVI"),
    SemEntry::native("MVNI"),
    // farm64 alias-resolves InsGeneral/InsElement encodings to `MOV`; the MOV
    // shadow program selects lane-insert semantics from operand-lane metadata.
    SemEntry::native("ZIP1"),
    SemEntry::native("XTN"),
    SemEntry::native("XTN2"),
];

pub(super) const WIDENING_ENTRIES: &[SemEntry] = &[
    // ── widening / reducing vector integer (NEON) ──
    SemEntry::native("SADDL"),
    SemEntry::native("UADDL"),
    SemEntry::native("SSUBL"),
    SemEntry::native("USUBL"),
    SemEntry::native("SADDL2"),
    SemEntry::native("UADDL2"),
    SemEntry::native("SSUBL2"),
    SemEntry::native("USUBL2"),
    SemEntry::native("SMLAL"),
    SemEntry::native("UMLAL"),
    SemEntry::native("SMLSL"),
    SemEntry::native("UMLSL"),
    SemEntry::native("SMLAL2"),
    SemEntry::native("UMLAL2"),
    SemEntry::native("SMLSL2"),
    SemEntry::native("UMLSL2"),
    SemEntry::native("SXTL2"),
    SemEntry::native("UXTL2"),
    SemEntry::native("ADDP"),
    SemEntry::native("SADDLP"),
    SemEntry::native("UADDLP"),
    SemEntry::native("SADALP"),
    SemEntry::native("UADALP"),
    SemEntry::native("ADDV"),
    SemEntry::native("UADDLV"),
    SemEntry::native("SADDLV"),
    SemEntry::native("SMAXV"),
    SemEntry::native("UMAXV"),
    SemEntry::native("SMINV"),
    SemEntry::native("UMINV"),
    // NEON vector floating-point compare-to-mask + fused multiply-accumulate.
    SemEntry::native("FCMEQ"),
    SemEntry::native("FCMGT"),
    SemEntry::native("FCMGE"),
    SemEntry::native("FCMLT"),
    SemEntry::native("FCMLE"),
    SemEntry::native("FACGE"),
    SemEntry::native("FACGT"),
    SemEntry::native("FMLA"),
    SemEntry::native("FMLS"),
    // Directed-rounding FRINT variants + FP absolute difference.
    SemEntry::native("FRINTP"),
    SemEntry::native("FRINTM"),
    SemEntry::native("FRINTZ"),
    SemEntry::native("FABD"),
    SemEntry::native("FMAXNM"),
    SemEntry::native("FMINNM"),
    SemEntry::native("FADDP"),
    SemEntry::native("FMAXP"),
    SemEntry::native("FMINP"),
    SemEntry::native("FMAXNMP"),
    SemEntry::native("FMINNMP"),
    SemEntry::native("FMAXV"),
    SemEntry::native("FMINV"),
    SemEntry::native("FMAXNMV"),
    SemEntry::native("FMINNMV"),
];

pub(super) const EXTENSION_ENTRIES: &[SemEntry] = &[
    // Common fixed-width Advanced SIMD integer families. Kept append-only so
    // every previously published table index retains its numeric identity;
    // `program_for` shadows these native rows with compositional programs.
    SemEntry::native("ABS"),
    SemEntry::native("SMAX"),
    SemEntry::native("UMAX"),
    SemEntry::native("SMIN"),
    SemEntry::native("UMIN"),
    SemEntry::native("SQADD"),
    SemEntry::native("UQADD"),
    SemEntry::native("SQSUB"),
    SemEntry::native("UQSUB"),
    SemEntry::native("SHADD"),
    SemEntry::native("UHADD"),
    SemEntry::native("SRHADD"),
    SemEntry::native("URHADD"),
    SemEntry::native("SRSHR"),
    SemEntry::native("URSHR"),
    SemEntry::native("SLI"),
    SemEntry::native("SRI"),
    SemEntry::native("SSHLL"),
    SemEntry::native("USHLL"),
    SemEntry::native("SSHLL2"),
    SemEntry::native("USHLL2"),
    // Fixed-width widening/narrowing tranche. The existing scalar SMULL/UMULL
    // rows above remain shared with their vector forms; every row here is
    // shadowed by an arrangement-aware program in `program_for`.
    SemEntry::native("SADDW"),
    SemEntry::native("UADDW"),
    SemEntry::native("SSUBW"),
    SemEntry::native("USUBW"),
    SemEntry::native("SADDW2"),
    SemEntry::native("UADDW2"),
    SemEntry::native("SSUBW2"),
    SemEntry::native("USUBW2"),
    SemEntry::native("ADDHN"),
    SemEntry::native("SUBHN"),
    SemEntry::native("RADDHN"),
    SemEntry::native("RSUBHN"),
    SemEntry::native("ADDHN2"),
    SemEntry::native("SUBHN2"),
    SemEntry::native("RADDHN2"),
    SemEntry::native("RSUBHN2"),
    SemEntry::native("SQXTN"),
    SemEntry::native("UQXTN"),
    SemEntry::native("SQXTUN"),
    SemEntry::native("SQXTN2"),
    SemEntry::native("UQXTN2"),
    SemEntry::native("SQXTUN2"),
    SemEntry::native("SMULL2"),
    SemEntry::native("UMULL2"),
    // Fixed-width Advanced SIMD table lookup. SVE/SME forms share decoder
    // mnemonics but are rejected by the adapter's scalable-profile boundary.
    SemEntry::native("TBL"),
    SemEntry::native("TBX"),
    // Fixed-width signed saturating doubling multiply. SVE/SME forms which
    // share a base mnemonic remain outside the adapter's fixed-width profile.
    SemEntry::native("SQDMULH"),
    SemEntry::native("SQRDMULH"),
    SemEntry::native("SQRDMLAH"),
    SemEntry::native("SQRDMLSH"),
    SemEntry::native("SQDMULL"),
    SemEntry::native("SQDMULL2"),
    SemEntry::native("SQDMLAL"),
    SemEntry::native("SQDMLAL2"),
    SemEntry::native("SQDMLSL"),
    SemEntry::native("SQDMLSL2"),
];

/// The NEON bitwise selects — the consumers of a `CM*` compare mask.
///
/// A category slice of their own, appended as the LAST part of `TABLE_PARTS`, so
/// no already-published decoder-facing semantic index moves (the invariant
/// `table.rs` documents for the historical part order).
pub(super) const BIT_SELECT_ENTRIES: &[SemEntry] = &[
    SemEntry::native("BSL"),
    SemEntry::native("BIT"),
    SemEntry::native("BIF"),
];

pub(super) const PAIRWISE_MINMAX_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SMAXP"),
    SemEntry::native("UMAXP"),
    SemEntry::native("SMINP"),
    SemEntry::native("UMINP"),
];

pub(super) const SHIFT_GAP_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SSRA"),
    SemEntry::native("USRA"),
    SemEntry::native("SRSRA"),
    SemEntry::native("URSRA"),
    SemEntry::native("SHRN"),
    SemEntry::native("SHRN2"),
    SemEntry::native("RSHRN"),
    SemEntry::native("RSHRN2"),
];

pub(super) const REPLICATE_LOAD_ENTRIES: &[SemEntry] = &[
    SemEntry::native("LD2R"),
    SemEntry::native("LD3R"),
    SemEntry::native("LD4R"),
];

pub(super) const POLYNOMIAL_BYTE_ENTRIES: &[SemEntry] = &[SemEntry::native("PMUL")];

pub(super) const ABSOLUTE_DIFFERENCE_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SABD"),
    SemEntry::native("UABD"),
    SemEntry::native("SABA"),
    SemEntry::native("UABA"),
    SemEntry::native("SABDL"),
    SemEntry::native("UABDL"),
    SemEntry::native("SABDL2"),
    SemEntry::native("UABDL2"),
    SemEntry::native("SABAL"),
    SemEntry::native("UABAL"),
    SemEntry::native("SABAL2"),
    SemEntry::native("UABAL2"),
];

pub(super) const HALVING_AND_LONG_SHIFT_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SHSUB"),
    SemEntry::native("UHSUB"),
    SemEntry::native("SHLL"),
    SemEntry::native("SHLL2"),
];

pub(super) const UNARY_AND_MIXED_SATURATING_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SQABS"),
    SemEntry::native("SQNEG"),
    SemEntry::native("SUQADD"),
    SemEntry::native("USQADD"),
];

pub(super) const ADJUSTED_SHIFT_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SRSHL"),
    SemEntry::native("URSHL"),
    SemEntry::native("SQSHL"),
    SemEntry::native("UQSHL"),
    SemEntry::native("SQRSHL"),
    SemEntry::native("UQRSHL"),
];

pub(super) const SATURATING_SHIFT_NARROW_ENTRIES: &[SemEntry] = &[
    SemEntry::native("SQSHLU"),
    SemEntry::native("SQSHRN"),
    SemEntry::native("SQSHRN2"),
    SemEntry::native("UQSHRN"),
    SemEntry::native("UQSHRN2"),
    SemEntry::native("SQRSHRN"),
    SemEntry::native("SQRSHRN2"),
    SemEntry::native("UQRSHRN"),
    SemEntry::native("UQRSHRN2"),
    SemEntry::native("SQSHRUN"),
    SemEntry::native("SQSHRUN2"),
    SemEntry::native("SQRSHRUN"),
    SemEntry::native("SQRSHRUN2"),
];

pub(super) const INTEGER_ESTIMATE_ENTRIES: &[SemEntry] =
    &[SemEntry::native("URECPE"), SemEntry::native("URSQRTE")];
