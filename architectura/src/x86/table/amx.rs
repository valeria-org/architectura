use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── AMX (tile matrix) — modeled as programs with tile-register + memory
    //    dataflow; the matrix arithmetic is an opaque intrinsic (see programs.rs).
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
