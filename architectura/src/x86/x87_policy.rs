//! The x87 implementation-choice keys and the Intel Core bindings.
//!
//! The exact x87 routes (`semantics/x86/x87_exact.asem`) and the state-image
//! routes declare every implementation-defined x87 behaviour as an
//! `implementation_defined` choice keyed in the x87 range (8900-8999):
//!
//! | key  | scope            | meaning                                                         |
//! |------|------------------|-----------------------------------------------------------------|
//! | 8900 | machine profile  | FOP compatibility mode: FOP recorded by every non-control insn  |
//! | 8901 | machine profile  | `CPUID.7.0:EBX[6]`: FDP/FDS recorded only on unmasked exceptions  |
//! | 8902 | machine profile  | `CPUID.7.0:EBX[13]`: FCS/FDS deprecated (recorded as zero)        |
//! | 8903 | machine profile  | precision of the reserved FCW.PC encoding 01 (as PC 00/10/11)   |
//! | 8904 | machine profile  | FCOMI/FUCOMI(P) keep C1 unless a stack fault (SDM: cleared)     |
//! | 8905 | instruction exec | FPREM/FPREM1 partial reduction N = 32 + ((D + c) mod 32)        |
//! | 8906 | machine profile  | ignored 8087/287 controls (FENI..FRSTPM) record FIP like FNOP   |
//! | 8907 | machine profile  | the 387SL signature word (FNSTSG)                               |
//! | 8908 | machine profile  | FNSTENV/FNSAVE reserved image halves: bit 16 written, 15:0 fill |
//! | 8909 | machine profile  | FXSAVE reserved bytes: bit 0 header (byte 5, 14-15, 22-23), 1   |
//! |      |                  | FOP bits 15:11, 2 ST(i) padding, 3 bytes 416-463, 4 XMM8-15     |
//! |      |                  | rows outside 64-bit mode zeroed; bit 5 MXCSR_MASK reported as 0 |
//! | 8910 | machine profile  | FXRSTOR64 sign-extends the restored FDP from FPU_POINTER_BITS   |
//! |      |                  | like FIP (1) or keeps all 64 image bits (0)                     |
//! | 8911 | machine profile  | EMMS/FEMMS resets X87_TOP (and FPSW.TOP) to 0 (1, Intel) or     |
//! |      |                  | leaves TOP unchanged (0, AMD)                                   |
//! | 8913 | machine profile  | FXSAVE writes zero FOP, FIP and FDP when FSW.ES is clear        |
//! | 8914 | machine profile  | FXRSTOR updates the x87 error pointers only with FSW.ES set    |
//! | 8915 | machine profile  | FYL2XP1 returns finite x <= -1 with PE for finite nonzero y      |
//! | 8916 | machine profile  | FSTPNCE with an empty source uses ordinary FSTP underflow        |
//! | 8917 | machine profile  | FYL2XP1 uses AMD's wider positive interval for exact edges       |
//!
//! 8902 and 8908/8909 also govern the FNSTENV/FNSAVE and FXSAVE images, 8910
//! the FXRSTOR64 pointers. Concrete environments bind `(key, value)`
//! from [`INTEL_CORE_POLICY`] to reproduce a current Intel Core processor.

pub use crate::x86::programs::generated_choices_programs::{
    EMMS_RESETS_TOP_KEY, ENVIRONMENT_RESERVED_FILL_KEY, FCOMI_C1_PRESERVED_KEY,
    FCS_FDS_DEPRECATED_KEY, FDP_EXCEPTION_ONLY_KEY, FDP_RESTORE_CANONICAL_KEY,
    FOP_COMPATIBILITY_KEY, FSTPNCE_CHECKS_STACK_UNDERFLOW_KEY,
    FXRSTOR_POINTERS_ON_EXCEPTION_ONLY_KEY, FXSAVE_RESERVED_KEY, FXSAVE_ZERO_IDLE_POINTERS_KEY,
    FYL2XP1_NEGATIVE_PASSTHROUGH_KEY, FYL2XP1_WIDE_POSITIVE_DOMAIN_KEY, LEGACY_CONTROL_POINTER_KEY,
    PARTIAL_REMAINDER_KEY, RESERVED_PRECISION_KEY, SIGNATURE_WORD_KEY,
};

/// The implementation choices observed on current Intel Core processors
/// (FXRSTOR seed / FXSAVE readback on Arrow Lake): no FOP compatibility mode,
/// FDP/FDS only on unmasked exceptions, deprecated FCS/FDS, reserved PC 01
/// behaves as extended precision, FCOMI keeps C1, the ignored 8087/287
/// controls record nothing, partial remainder offset 0, FNSTENV/FNSAVE write
/// FFFFh into the reserved halves, FXSAVE zeroes the header, FOP and ST(i)
/// padding but leaves bytes 416-463 and the legacy XMM8-15 rows unwritten and
/// reports MXCSR_MASK, and FXRSTOR64 keeps all 64 FDP bits (only FIP is
/// sign-extended from the implemented width). Concrete environments bind
/// `(key, value)` from this table to reproduce that part. The FSTPNCE empty-source
/// rule and the FYL2XP1 positive domain follow Intel's instruction reference.
pub const INTEL_CORE_POLICY: &[(u64, u64)] = &[
    (FOP_COMPATIBILITY_KEY, 0),
    (FDP_EXCEPTION_ONLY_KEY, 1),
    (FCS_FDS_DEPRECATED_KEY, 1),
    (RESERVED_PRECISION_KEY, 3),
    (FCOMI_C1_PRESERVED_KEY, 1),
    (PARTIAL_REMAINDER_KEY, 0),
    (LEGACY_CONTROL_POINTER_KEY, 0),
    (ENVIRONMENT_RESERVED_FILL_KEY, 0x1_ffff),
    (FXSAVE_RESERVED_KEY, 0b00_0111),
    (FDP_RESTORE_CANONICAL_KEY, 0),
    (EMMS_RESETS_TOP_KEY, 1),
    (FXSAVE_ZERO_IDLE_POINTERS_KEY, 0),
    (FXRSTOR_POINTERS_ON_EXCEPTION_ONLY_KEY, 0),
    (FSTPNCE_CHECKS_STACK_UNDERFLOW_KEY, 0),
    (FYL2XP1_WIDE_POSITIVE_DOMAIN_KEY, 0),
];

/// The [`INTEL_CORE_POLICY`] value bound to `key`, if any.
#[must_use]
pub fn intel_core_policy(key: u64) -> Option<u64> {
    INTEL_CORE_POLICY
        .iter()
        .find_map(|&(k, value)| (k == key).then_some(value))
}
