use super::*;

pub(super) const RCPC_PAIR_ENTRIES: &[SemEntry] =
    &[SemEntry::native("STILP"), SemEntry::native("LDIAPP")];

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── load / store ──
    SemEntry::sem("LDR", Pattern::Load, OpKind::None, F::None),
    SemEntry::sem("LDUR", Pattern::Load, OpKind::None, F::None),
    SemEntry::sem("LDRB", Pattern::LoadExtend, OpKind::Zext, F::None).narrow(8),
    SemEntry::sem("LDRH", Pattern::LoadExtend, OpKind::Zext, F::None).narrow(16),
    SemEntry::sem("LDRSB", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(8),
    SemEntry::sem("LDRSH", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(16),
    SemEntry::sem("LDRSW", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(32),
    SemEntry::sem("STR", Pattern::Store, OpKind::None, F::None),
    SemEntry::sem("STUR", Pattern::Store, OpKind::None, F::None),
    SemEntry::sem("STRB", Pattern::Store, OpKind::None, F::None),
    SemEntry::sem("STRH", Pattern::Store, OpKind::None, F::None),
    SemEntry::native("LDP"),
    SemEntry::native("LDNP"),
    SemEntry::native("STP"),
    SemEntry::native("STNP"),
    SemEntry::native("LDPSW"),
    SemEntry::native("LDXR"),
    SemEntry::native("STXR"),
    SemEntry::native("LDAXR"),
    SemEntry::native("STLXR"),
    SemEntry::native("LDXP"),
    SemEntry::native("STXP"),
    SemEntry::native("LDAXP"),
    SemEntry::native("STLXP"),
    SemEntry::native("LDAR"),
    SemEntry::native("STLR"),
    // ── vector structured load / store (NEON) ──
    SemEntry::native("LD1"),
    SemEntry::native("LD2"),
    SemEntry::native("LD3"),
    SemEntry::native("LD4"),
    SemEntry::native("ST1"),
    SemEntry::native("ST2"),
    SemEntry::native("ST3"),
    SemEntry::native("ST4"),
    SemEntry::native("LD1R"),
];

// Append through TABLE_PARTS: never insert new rows into the historical slice.
pub(super) const UNSCALED_NARROW_ENTRIES: &[SemEntry] = &[
    SemEntry::sem("LDURB", Pattern::LoadExtend, OpKind::Zext, F::None).narrow(8),
    SemEntry::sem("LDURH", Pattern::LoadExtend, OpKind::Zext, F::None).narrow(16),
    SemEntry::sem("LDURSB", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(8),
    SemEntry::sem("LDURSH", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(16),
    SemEntry::sem("LDURSW", Pattern::LoadExtend, OpKind::Sext, F::None).narrow(32),
    SemEntry::sem("STURB", Pattern::Store, OpKind::None, F::None),
    SemEntry::sem("STURH", Pattern::Store, OpKind::None, F::None),
];

pub(super) const ORDERED_NARROW_ENTRIES: &[SemEntry] = &[
    SemEntry::native("LDARB"),
    SemEntry::native("LDARH"),
    SemEntry::native("STLRB"),
    SemEntry::native("STLRH"),
];

pub(super) const RCPC_ENTRIES: &[SemEntry] = &[
    SemEntry::native("LDAPR"),
    SemEntry::native("LDAPRB"),
    SemEntry::native("LDAPRH"),
    SemEntry::native("LDAPUR"),
    SemEntry::native("LDAPURB"),
    SemEntry::native("LDAPURH"),
    SemEntry::native("LDAPURSB"),
    SemEntry::native("LDAPURSH"),
    SemEntry::native("LDAPURSW"),
    SemEntry::native("STLUR"),
    SemEntry::native("STLURB"),
    SemEntry::native("STLURH"),
];

pub(super) const UNPRIVILEGED_ENTRIES: &[SemEntry] = &[
    SemEntry::native("LDTR"),
    SemEntry::native("LDTRB"),
    SemEntry::native("LDTRH"),
    SemEntry::native("LDTRSB"),
    SemEntry::native("LDTRSH"),
    SemEntry::native("LDTRSW"),
    SemEntry::native("STTR"),
    SemEntry::native("STTRB"),
    SemEntry::native("STTRH"),
];

/// FEAT_LOR access contracts, appended without changing published indices.
pub(super) const LIMITED_ORDER_ENTRIES: &[SemEntry] = &[
    SemEntry::native("LDLAR"),
    SemEntry::native("LDLARB"),
    SemEntry::native("LDLARH"),
    SemEntry::native("STLLR"),
    SemEntry::native("STLLRB"),
    SemEntry::native("STLLRH"),
];
