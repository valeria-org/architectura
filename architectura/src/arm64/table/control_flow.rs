use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── branch forms with architectural dataflow / computed targets ──
    // Pure B/B.cond/CBZ/TBZ edges remain decoder-owned CFG metadata.
    SemEntry::native("BL"),
    SemEntry::native("BLR"),
    SemEntry::native("BR"),
    SemEntry::native("RET"),
    // NEON per-byte population count — the shared `Unary` template folds it per
    // lane (`.8B`/`.16B` = 8-bit lanes) via `IsVector`.
    SemEntry::sem("CNT", Pattern::Unary, un(UnOp::Popcnt), F::None),
];
