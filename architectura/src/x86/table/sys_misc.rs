use super::*;

// System, security, and vendor-extension rows whose routes are authored in
// `semantics/x86/{monitor_wait,tsx,user_interrupts,secure_enclaves,sys_misc,
// system_transitions,privileged_misc}.asem`. Every row has a generated program;
// none relies on the operand-free opaque fallback.
pub(super) const ENTRIES: &[SemEntry] = &[
    // AMD MONITORX/MWAITX and CLZERO; the WAITPKG and MONITOR rows predate this
    // slice.
    SemEntry::sys("MONITORX", &[]),
    SemEntry::sys("MWAITX", &[]),
    SemEntry::sys("CLZERO", &[]),
    // Enqueue stores (DSA/IAA work submission).
    SemEntry::sys("ENQCMD", &[]),
    SemEntry::sys("ENQCMDS", &[]),
    // Intel PT, ICEBP, SMM, SMX.
    SemEntry::sys("PTWRITE", &[]),
    SemEntry::sys("INT1", &[]),
    SemEntry::sys("RSM", &[]),
    SemEntry::sys("GETSEC", &[]),
    SemEntry::sys("GETSECQ", &[]),
    // Prefetch with intent to write into T1.
    SemEntry::sys("PREFETCHWT1", &[]),
    // History reset, persistent-memory commit, AMD MCOMMIT/RDPRU.
    SemEntry::sys("HRESET", &[]),
    SemEntry::sys("PCOMMIT", &[]),
    SemEntry::sys("MCOMMIT", &[]),
    SemEntry::sys("RDPRU", &[]),
    // TSXLDTRK.
    SemEntry::sys("XSUSLDTRK", &[]),
    SemEntry::sys("XRESLDTRK", &[]),
    // User interrupts.
    SemEntry::sys("CLUI", &[]),
    SemEntry::sys("STUI", &[]),
    SemEntry::sys("TESTUI", &[]),
    SemEntry::sys("SENDUIPI", &[]),
    SemEntry::sys("UIRET", &[]),
    // Platform configuration and key binding.
    SemEntry::sys("PCONFIG", &[]),
    SemEntry::sys("PBNDKB", &[]),
    // AMD SEV-SNP.
    SemEntry::sys("PSMASH", &[]),
    SemEntry::sys("PVALIDATE", &[]),
    SemEntry::sys("RMPADJUST", &[]),
    SemEntry::sys("RMPUPDATE", &[]),
    SemEntry::sys("RMPQUERY", &[]),
    // Intel TDX.
    SemEntry::sys("TDCALL", &[]),
    SemEntry::sys("SEAMCALL", &[]),
    SemEntry::sys("SEAMOPS", &[]),
    SemEntry::sys("SEAMRET", &[]),
    // Intel SGX.
    SemEntry::sys("ENCLS", &[]),
    SemEntry::sys("ENCLU", &[]),
    SemEntry::sys("ENCLV", &[]),
    // FRED event returns.
    SemEntry::sys("ERETS", &[]),
    SemEntry::sys("ERETU", &[]),
    // REX.W SYSRET/SYSEXIT: return to 64-bit code with the whole of RCX/RDX
    // (iced spells them `Sysretq`/`Sysexitq`, distinct mnemonics).
    SemEntry::sys("SYSRETQ", &[]),
    SemEntry::sys("SYSEXITQ", &[]),
    // AMD Lightweight Profiling (Family 15h).
    SemEntry::sys("LLWPCB", &[]),
    SemEntry::sys("SLWPCB", &[]),
    SemEntry::sys("LWPINS", &[]),
    SemEntry::sys("LWPVAL", &[]),
    // IA-64 JMPE (Itanium IA-32 execution layer; #UD everywhere else).
    SemEntry::sys("JMPE", &[]),
];
