use super::*;

// Opt-in decoder personalities whose instructions belong to one research chip,
// to undocumented debug microcode, or to the 8086/8088 alone: Intel SCC
// CL1INVMB, the undocumented Intel RDUDBG/WRUDBG, and 8086 POP CS. Every row
// is authored by `semantics/x86/undocumented_legacy.asem`; `POP_CS` is keyed by
// `Code::Popw_CS` in `decode::vendor_code_index` because its iced mnemonic is
// the shared `POP`.
pub(super) const ENTRIES: &[SemEntry] = &[
    SemEntry::native("CL1INVMB"),
    SemEntry::native("RDUDBG"),
    SemEntry::native("WRUDBG"),
    SemEntry::native("POP_CS"),
];
