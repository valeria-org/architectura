use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── system & barriers ── (programs in programs.rs supersede the pattern)
    SemEntry::native("DMB"),
    SemEntry::native("DSB"),
    SemEntry::native("ISB"),
    SemEntry::native("SVC"),
    SemEntry::native("HVC"),
    SemEntry::native("SMC"),
    SemEntry::native("BRK"),
    SemEntry::native("HLT"),
    SemEntry::native("MRS"),
    SemEntry::native("MSR"),
    // NOP and generic HINT have no modeled architectural state change. YIELD is
    // a scheduling hint. It and the wait/event and synchronization hints
    // preserve their decoded forms through `semantics/arm64/execution_hints.asem`.
    // PRFM/PRFUM have a structured cache-visible prefetch program.
    SemEntry::nop("NOP"),
    SemEntry::nop("HINT"),
    SemEntry::preserve_form("YIELD"),
    SemEntry::preserve_form("WFE"),
    SemEntry::preserve_form("WFI"),
    SemEntry::preserve_form("SEV"),
    SemEntry::preserve_form("SEVL"),
    SemEntry::preserve_form("ESB"),
    SemEntry::preserve_form("PSB"),
    SemEntry::preserve_form("CSDB"),
    SemEntry::native("PRFM"),
    SemEntry::native("PRFUM"),
];

pub(super) const CRC_AND_FLAG_ENTRIES: &[SemEntry] = &[
    SemEntry::native("CRC32B"),
    SemEntry::native("CRC32H"),
    SemEntry::native("CRC32W"),
    SemEntry::native("CRC32X"),
    SemEntry::native("CRC32CB"),
    SemEntry::native("CRC32CH"),
    SemEntry::native("CRC32CW"),
    SemEntry::native("CRC32CX"),
    SemEntry::native("CFINV"),
    SemEntry::native("AXFLAG"),
    SemEntry::native("XAFLAG"),
    SemEntry::native("RMIF"),
    SemEntry::native("SETF8"),
    SemEntry::native("SETF16"),
];

// Append to the combined table to preserve every existing decoder-facing index.
pub(super) const UNDEFINED_ENTRIES: &[SemEntry] = &[SemEntry::native("UDF")];

pub(super) const RESERVATION_CLEAR_ENTRIES: &[SemEntry] = &[SemEntry::native("CLREX")];

pub(super) const SUPPLEMENTAL_ENTRIES: &[SemEntry] = &[
    SemEntry::nop("HINTE"),
    SemEntry::native("PACIA171615"),
    SemEntry::native("PACIB171615"),
    SemEntry::native("AUTIA171615"),
    SemEntry::native("AUTIB171615"),
    SemEntry::native("LDA64B"),
    SemEntry::native("STL64B"),
    SemEntry::native("STL64BV"),
    SemEntry::native("STL64BV0"),
    SemEntry::native("CFLTGT"),
    SemEntry::native("CFLTLT"),
    SemEntry::native("CFLTGE"),
    SemEntry::native("CFLTHI"),
    SemEntry::native("CFLTLO"),
    SemEntry::native("CFLTHS"),
    SemEntry::native("CFLTEQ"),
    SemEntry::native("CFLTNE"),
    SemEntry::native("FLT"),
    SemEntry::native("TFLTZ"),
    SemEntry::native("TFLTNZ"),
    SemEntry::native("LDAPRO"),
    SemEntry::native("STLRO"),
    SemEntry::native("SLBND"),
    SemEntry::native("SRLS"),
];
