use super::*;

pub(super) const BASE_ENTRIES: &[SemEntry] = &[
    // ── NEON crypto ──
    SemEntry::native("PMULL"),
    SemEntry::native("PMULL2"),
    // ── crypto: AES (FEAT_AES) ──
    SemEntry::native("AESE"),
    SemEntry::native("AESD"),
    SemEntry::native("AESMC"),
    SemEntry::native("AESIMC"),
    // ── crypto: SHA-256 (FEAT_SHA256) ──
    SemEntry::native("SHA256H"),
    SemEntry::native("SHA256H2"),
    SemEntry::native("SHA256SU0"),
    SemEntry::native("SHA256SU1"),
    // ── crypto: SHA-1 (FEAT_SHA1) ──
    SemEntry::native("SHA1C"),
    SemEntry::native("SHA1P"),
    SemEntry::native("SHA1M"),
    SemEntry::native("SHA1H"),
    SemEntry::native("SHA1SU0"),
    SemEntry::native("SHA1SU1"),
];

pub(super) const EXTENSION_ENTRIES: &[SemEntry] = &[
    // Fixed-width Armv8.2/8.4 crypto extensions.  Append-only preserves every
    // previously published row index; compositional programs shadow the rows.
    SemEntry::native("SHA512H"),
    SemEntry::native("SHA512H2"),
    SemEntry::native("SHA512SU0"),
    SemEntry::native("SHA512SU1"),
    SemEntry::native("EOR3"),
    SemEntry::native("BCAX"),
    SemEntry::native("RAX1"),
    SemEntry::native("XAR"),
    SemEntry::native("SM3SS1"),
    SemEntry::native("SM3TT1A"),
    SemEntry::native("SM3TT1B"),
    SemEntry::native("SM3TT2A"),
    SemEntry::native("SM3TT2B"),
    SemEntry::native("SM3PARTW1"),
    SemEntry::native("SM3PARTW2"),
    SemEntry::native("SM4E"),
    SemEntry::native("SM4EKEY"),
];
