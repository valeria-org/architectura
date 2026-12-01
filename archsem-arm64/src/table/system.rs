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
    // a scheduling hint: source-form-preserving recompilers must retain it
    // (`semantics/arm64/execution_hints.asem`). Wait/event and synchronization
    // instructions have no program and are refused, so consumers cannot erase
    // them as exact no-ops. PRFM/PRFUM are native rows shadowed by a structured
    // cache-visible prefetch program in `program_for`.
    SemEntry::nop("NOP"),
    SemEntry::nop("HINT"),
    SemEntry::preserve_form("YIELD"),
    SemEntry::sys("WFE", &[]),
    SemEntry::sys("WFI", &[]),
    SemEntry::sys("SEV", &[]),
    SemEntry::sys("SEVL", &[]),
    SemEntry::sys("ESB", &[]),
    SemEntry::sys("PSB", &[]),
    SemEntry::sys("CSDB", &[]),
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
