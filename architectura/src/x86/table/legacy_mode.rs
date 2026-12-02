use super::*;

// Instructions that exist only outside 64-bit mode, or whose legacy-mode
// encodings need a route of their own. Appended after every historical slice
// so existing semantic indices keep their numeric identity.
pub(super) const ENTRIES: &[SemEntry] = &[
    // BCD adjustments and SALC (invalid in 64-bit mode).
    SemEntry::native("AAA"),
    SemEntry::native("AAS"),
    SemEntry::native("DAA"),
    SemEntry::native("DAS"),
    SemEntry::native("AAM"),
    SemEntry::native("AAD"),
    SemEntry::native("SALC"),
    // Push/pop all general-purpose registers (invalid in 64-bit mode).
    SemEntry::native("PUSHA"),
    SemEntry::native("PUSHAD"),
    SemEntry::native("POPA"),
    SemEntry::native("POPAD"),
    // Count-register conditional jumps; the count width is the address size.
    SemEntry::native("JCXZ"),
    SemEntry::native("JECXZ"),
    SemEntry::native("JRCXZ"),
    // Array bounds check (invalid in 64-bit mode).
    SemEntry::native("BOUND"),
    // Far control transfers through a segment selector.
    SemEntry::native("CALLF"),
    SemEntry::native("JMPF"),
    SemEntry::native("RETF"),
    // PUSH/POP of a segment register: the stack slot is the operand size while
    // the operand is a 16-bit selector, and POP loads a descriptor, so they do
    // not share the general-purpose PUSH/POP rows.
    SemEntry::native("PUSH_SREG"),
    SemEntry::native("POP_SREG"),
];
