use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // x87 encodings that had no row. Their default routes are the exact
    // `x87_exact.asem` routes: the waiting FCLEX and the non-waiting FNINIT,
    // FFREEP ST(i) (free and pop), the 287 FSETPM/FNSETPM and 287XL FRSTPM
    // (ignored by the 387 and later), the 387SL device/signature word stores,
    // and the Cyrix/Geode FTSTP and round-to-integer variants.
    SemEntry::native("FCLEX"),
    SemEntry::native("FNINIT"),
    SemEntry::native("FFREEP"),
    SemEntry::native("FSETPM"),
    SemEntry::native("FNSETPM"),
    SemEntry::native("FRSTPM"),
    SemEntry::native("FSTDW"),
    SemEntry::native("FNSTDW"),
    SemEntry::native("FSTSG"),
    SemEntry::native("FNSTSG"),
    SemEntry::native("FTSTP"),
    SemEntry::native("FRICHOP"),
    SemEntry::native("FRINEAR"),
    SemEntry::native("FRINT2"),
];
