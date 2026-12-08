//! Architecture-neutral native operation identities.
//!
//! When a decoded instruction corresponds directly to a standard hardware or
//! compiler-IR primitive (floating-point rounding/min/max/sqrt/FMA/compare,
//! bit-counting/reversal, or saturating integer arithmetic), Architectura can
//! report its [`NativeOpIdentity`] alongside the lifted RTL fragment.
//!
//! A downstream compiler may lower the instruction as a single native op under
//! equivalent guest control state (as declared by [`NativeOpIdentity::control`]
//! and [`NativeOpIdentity::updates_fp_status`]), while retaining the lifted
//! RTL program as the exact executable reference.

use architectura_core::RegisterId;

/// Broad operation family of a [`NativeOpIdentity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NativeOpFamily {
    /// IEEE floating-point min/max, rounding, square root, FMA, or compare.
    FloatingPoint,
    /// Bit-counting, bit reversal, byte swap, or non-flag rotate (`LZCNT`,
    /// `TZCNT`, `POPCNT`, `BSWAP`, `RORX`, `CLZ`, `CNT`, `RBIT`, `REV*`).
    BitManip,
    /// Saturating signed/unsigned integer addition or subtraction (`PADDS*`,
    /// `PADDUS*`, `PSUBS*`, `PSUBUS*`, `SQADD`, `UQADD`, `SQSUB`, `UQSUB`).
    SaturatingArith,
}

/// Architectural control-register bits consulted by a native operation (for
/// example AArch64 `FPCR` or x86 `MXCSR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeControlDependency {
    /// Architectural control register identity (`FPCR`, `MXCSR`, etc.).
    pub register: RegisterId,
    /// Bitmask of control-register bits consulted for value, cumulative status,
    /// or exception traps.
    pub mask: u32,
}

/// Architecture-neutral native operation identity for one decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeOpIdentity {
    pub family: NativeOpFamily,
    /// Canonical semantic-table mnemonic (e.g. `"FMAXNM"`, `"MINPS"`,
    /// `"VFMADD132PS"`, `"LZCNT"`, `"PADDSW"`).
    pub operation: &'static str,
    /// Bit width of each operated element/lane.
    pub element_bits: u16,
    /// Number of elements operated on (`1` for scalar forms, `> 1` for packed
    /// SIMD forms).
    pub lanes: u16,
    /// Architectural control-register bits consulted by this decoded form, if
    /// any.
    pub control: Option<NativeControlDependency>,
    /// Whether this decoded form folds IEEE sticky status into architectural FP
    /// status state (`FPSR`/`MXCSR`). `false` for non-FP ops and for `{sae}`
    /// forms that suppress all FP exceptions.
    pub updates_fp_status: bool,
}
