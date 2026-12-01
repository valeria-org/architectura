use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // Opmask AND-test + AVX-512DQ 64-bit packed multiply.
    SemEntry::native("KTESTB"),
    SemEntry::native("KTESTW"),
    SemEntry::native("KTESTD"),
    SemEntry::native("KTESTQ"),
    SemEntry::native("VPMULLQ"),
    // EVEX-only arithmetic qword shift (no SSE/VEX.WIG analog, so a fresh row).
    SemEntry::native("VPSRAQ"),
    // AVX-512 VBMI2 double shifts.  Appended rather than inserted above so
    // existing semantic indices retain their historical numeric identity.
    SemEntry::native("VPSHLDW"),
    SemEntry::native("VPSHLDD"),
    SemEntry::native("VPSHLDQ"),
    SemEntry::native("VPSHRDW"),
    SemEntry::native("VPSHRDD"),
    SemEntry::native("VPSHRDQ"),
    SemEntry::native("VPSHLDVW"),
    SemEntry::native("VPSHLDVD"),
    SemEntry::native("VPSHLDVQ"),
    SemEntry::native("VPSHRDVW"),
    SemEntry::native("VPSHRDVD"),
    SemEntry::native("VPSHRDVQ"),
    // AMD SSE4a bitfield operations and scalar non-temporal stores.
    SemEntry::native("EXTRQ"),
    SemEntry::native("INSERTQ"),
    SemEntry::native("MOVNTSS"),
    SemEntry::native("MOVNTSD"),
    // Legacy x87 rows lifted by the exact `x87_exact.asem` routes.
    SemEntry::native("FSTPNCE"),
    SemEntry::native("FENI"),
    SemEntry::native("FDISI"),
    SemEntry::native("FNENI"),
    SemEntry::native("FNDISI"),
    // MPX-aware decode paths require bounds state and faults that are not
    // represented yet. Preserve them as opaque effects instead of exact NOPs.
    SemEntry::sys("BNDMK", &[]),
    SemEntry::sys("BNDCL", &[]),
    SemEntry::sys("BNDCU", &[]),
    SemEntry::sys("BNDCN", &[]),
    SemEntry::sys("BNDMOV", &[]),
    SemEntry::sys("BNDLDX", &[]),
    SemEntry::sys("BNDSTX", &[]),
    SemEntry::nop("RESERVEDNOP"),
];
