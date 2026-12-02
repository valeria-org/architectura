use super::*;

// Near JMP (rel and r/m) and the Jcc condition family. The decoder maps all
// sixteen Jcc condition codes onto the one `Jcc` row, which evaluates the
// decoded predicate; `semantics/x86/near_branch.asem` routes both.
pub(super) const ENTRIES: &[SemEntry] = &[SemEntry::native("JMP"), SemEntry::native("Jcc")];
