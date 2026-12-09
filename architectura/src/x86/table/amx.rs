use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // AMX tile data, configuration, and arithmetic are modeled in amx_tile.asem.
    SemEntry::native("TDPBSSD"),
    SemEntry::native("TDPBSUD"),
    SemEntry::native("TDPBUSD"),
    SemEntry::native("TDPBUUD"),
    SemEntry::native("TDPBF16PS"),
    SemEntry::native("TDPFP16PS"),
    SemEntry::native("TILELOADD"),
    SemEntry::native("TILELOADDT1"),
    SemEntry::native("TILESTORED"),
    SemEntry::native("TILEZERO"),
    SemEntry::native("LDTILECFG"),
    SemEntry::native("STTILECFG"),
    SemEntry::native("TILERELEASE"),
];
