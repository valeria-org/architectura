use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── LSE atomics ── base mnemonics; the decoder's sem_index folds the
    // ordering (A/L/AL) and size (B/H) suffixes onto these. Programs supersede.
    SemEntry::native("LDADD"),
    SemEntry::native("LDCLR"),
    SemEntry::native("LDEOR"),
    SemEntry::native("LDSET"),
    SemEntry::native("LDSMAX"),
    SemEntry::native("LDSMIN"),
    SemEntry::native("LDUMAX"),
    SemEntry::native("LDUMIN"),
    SemEntry::native("SWP"),
    SemEntry::native("CAS"),
    SemEntry::native("CASP"),
    SemEntry::native("STADD"),
    SemEntry::native("STCLR"),
    SemEntry::native("STEOR"),
    SemEntry::native("STSET"),
    SemEntry::native("STSMAX"),
    SemEntry::native("STSMIN"),
    SemEntry::native("STUMAX"),
    SemEntry::native("STUMIN"),
];
