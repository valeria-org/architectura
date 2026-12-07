use super::*;

// MOV to and from the control and debug registers. They do not share the
// general-purpose `MOV` row: every access is #GP(0) unless CPL = 0, a
// debug-register access is #DB under DR7.GD, and a load crosses the opaque
// system-state boundary, none of which an ordinary MOV does.
// `decode::system_register_move_index` keys the rows by `Code`;
// `semantics/x86/system_state.asem` routes all four.
pub(super) const ENTRIES: &[SemEntry] = &[
    SemEntry::native("MOV_FROM_CR"),
    SemEntry::sys("MOV_TO_CR", &[]),
    SemEntry::native("MOV_FROM_DR"),
    SemEntry::sys("MOV_TO_DR", &[]),
];
