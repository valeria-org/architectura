//! The soft-float oracle against the executing CPU's own FMA unit.
//!
//! The generated corpus in `softfloat_ieee.rs` proves the implementation
//! matches *exact rational arithmetic*. That is the IEEE question. This file
//! asks the architectural one: does it match what an x86-64 part actually
//! does, including the MXCSR status bits — which is the claim an `Exact`
//! coverage label makes.
//!
//! Three behaviors here were discovered by this test rather than read out of a
//! manual, and each contradicted the first implementation:
//!
//! * A NaN operand *suppresses* the `0 × ∞` invalid operation entirely — the
//!   NaN propagates and `IE` stays clear.
//! * Negating a term (`VFMSUB`, `VFNMADD`) does **not** negate a propagated
//!   NaN, so a model that pre-negates an operand emits the wrong sign.
//! * A subnormal *input* raises `DE` with no other flag, and `DAZ` suppresses
//!   `DE` rather than merely changing the value.
//!
//! Instructions are written as inline assembly rather than intrinsics on
//! purpose: with intrinsics and constant operands, LLVM folds the operation at
//! compile time and the test silently measures LLVM's constant folder instead
//! of the CPU.

#![cfg(target_arch = "x86_64")]

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura_core::FpExceptionFlags;

/// Which fused form to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// `src2 × src1 + src3`
    MulAdd,
    /// `src2 × src1 − src3`
    MulSub,
    /// `−(src2 × src1) + src3`
    NegMulAdd,
    /// `−(src2 × src1) − src3`
    NegMulSub,
}

impl Form {
    const ALL: [Self; 4] = [Self::MulAdd, Self::MulSub, Self::NegMulAdd, Self::NegMulSub];

    fn signs(self) -> FmaSigns {
        match self {
            Self::MulAdd => FmaSigns {
                negate_product: false,
                negate_addend: false,
            },
            Self::MulSub => FmaSigns {
                negate_product: false,
                negate_addend: true,
            },
            Self::NegMulAdd => FmaSigns {
                negate_product: true,
                negate_addend: false,
            },
            Self::NegMulSub => FmaSigns {
                negate_product: true,
                negate_addend: true,
            },
        }
    }
}

/// MXCSR: exceptions masked, rounding and denormal policy per the case.
const MXCSR_MASK_ALL: u32 = 0x1F80;
const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_FTZ: u32 = 1 << 15;
const MXCSR_STATUS: u32 = 0x3F;

fn rounding_control(round: Rounding) -> Option<u32> {
    match round {
        Rounding::NearestEven => Some(0b00 << 13),
        Rounding::TowardNegative => Some(0b01 << 13),
        Rounding::TowardPositive => Some(0b10 << 13),
        Rounding::TowardZero => Some(0b11 << 13),
        // No MXCSR encoding exists for these; the rational-oracle corpus
        // covers them instead.
        Rounding::NearestAway | Rounding::Odd => None,
    }
}

/// Translate MXCSR's status bits into the neutral vocabulary.
fn status_from_mxcsr(bits: u32) -> FpExceptionFlags {
    let mut flags = FpExceptionFlags::NONE;
    for (bit, flag) in [
        (0, FpExceptionFlags::INVALID),
        (1, FpExceptionFlags::SUBNORMAL_INPUT),
        (2, FpExceptionFlags::DIVIDE_BY_ZERO),
        (3, FpExceptionFlags::OVERFLOW),
        (4, FpExceptionFlags::UNDERFLOW),
        (5, FpExceptionFlags::INEXACT),
    ] {
        if (bits >> bit) & 1 == 1 {
            flags = flags.union(flag);
        }
    }
    flags
}

/// Run one packed-single FMA on the CPU and return `(lane0, mxcsr_status)`.
///
/// `src1` is the destination operand, which is what the architecture ranks
/// first for NaN propagation.
fn native_ps(form: Form, src1: u32, src2: u32, src3: u32, csr_extra: u32) -> (u32, u32) {
    let input1 = [src1; 4];
    let input2 = [src2; 4];
    let input3 = [src3; 4];
    let mut output = [0u32; 4];
    let control = MXCSR_MASK_ALL | csr_extra;
    let mut status: u32 = 0;
    let restore = MXCSR_MASK_ALL;

    // SAFETY: every operand is a 16-byte aligned-by-`movups` (unaligned-safe)
    // load from a local array, the only registers written are xmm0-xmm2 and
    // the scratch MXCSR slots, and MXCSR is restored before returning.
    unsafe {
        match form {
            Form::MulAdd => core::arch::asm!(
                "ldmxcsr [{control}]",
                "movups xmm0, [{one}]",
                "movups xmm1, [{two}]",
                "movups xmm2, [{three}]",
                "vfmadd213ps xmm0, xmm1, xmm2",
                "movups [{out}], xmm0",
                "stmxcsr [{status}]",
                "ldmxcsr [{restore}]",
                control = in(reg) &control,
                one = in(reg) &input1,
                two = in(reg) &input2,
                three = in(reg) &input3,
                out = in(reg) &mut output,
                status = in(reg) &mut status,
                restore = in(reg) &restore,
                out("xmm0") _, out("xmm1") _, out("xmm2") _,
            ),
            Form::MulSub => core::arch::asm!(
                "ldmxcsr [{control}]",
                "movups xmm0, [{one}]",
                "movups xmm1, [{two}]",
                "movups xmm2, [{three}]",
                "vfmsub213ps xmm0, xmm1, xmm2",
                "movups [{out}], xmm0",
                "stmxcsr [{status}]",
                "ldmxcsr [{restore}]",
                control = in(reg) &control,
                one = in(reg) &input1,
                two = in(reg) &input2,
                three = in(reg) &input3,
                out = in(reg) &mut output,
                status = in(reg) &mut status,
                restore = in(reg) &restore,
                out("xmm0") _, out("xmm1") _, out("xmm2") _,
            ),
            Form::NegMulAdd => core::arch::asm!(
                "ldmxcsr [{control}]",
                "movups xmm0, [{one}]",
                "movups xmm1, [{two}]",
                "movups xmm2, [{three}]",
                "vfnmadd213ps xmm0, xmm1, xmm2",
                "movups [{out}], xmm0",
                "stmxcsr [{status}]",
                "ldmxcsr [{restore}]",
                control = in(reg) &control,
                one = in(reg) &input1,
                two = in(reg) &input2,
                three = in(reg) &input3,
                out = in(reg) &mut output,
                status = in(reg) &mut status,
                restore = in(reg) &restore,
                out("xmm0") _, out("xmm1") _, out("xmm2") _,
            ),
            Form::NegMulSub => core::arch::asm!(
                "ldmxcsr [{control}]",
                "movups xmm0, [{one}]",
                "movups xmm1, [{two}]",
                "movups xmm2, [{three}]",
                "vfnmsub213ps xmm0, xmm1, xmm2",
                "movups [{out}], xmm0",
                "stmxcsr [{status}]",
                "ldmxcsr [{restore}]",
                control = in(reg) &control,
                one = in(reg) &input1,
                two = in(reg) &input2,
                three = in(reg) &input3,
                out = in(reg) &mut output,
                status = in(reg) &mut status,
                restore = in(reg) &restore,
                out("xmm0") _, out("xmm1") _, out("xmm2") _,
            ),
        }
    }
    (output[0], status & MXCSR_STATUS)
}

/// The same, for packed doubles.
fn native_pd(form: Form, src1: u64, src2: u64, src3: u64, csr_extra: u32) -> (u64, u32) {
    let input1 = [src1; 2];
    let input2 = [src2; 2];
    let input3 = [src3; 2];
    let mut output = [0u64; 2];
    let control = MXCSR_MASK_ALL | csr_extra;
    let mut status: u32 = 0;
    let restore = MXCSR_MASK_ALL;

    macro_rules! run {
        ($mnemonic:literal) => {
            // SAFETY: as `native_ps`.
            unsafe {
                core::arch::asm!(
                    "ldmxcsr [{control}]",
                    "movupd xmm0, [{one}]",
                    "movupd xmm1, [{two}]",
                    "movupd xmm2, [{three}]",
                    concat!($mnemonic, " xmm0, xmm1, xmm2"),
                    "movupd [{out}], xmm0",
                    "stmxcsr [{status}]",
                    "ldmxcsr [{restore}]",
                    control = in(reg) &control,
                    one = in(reg) &input1,
                    two = in(reg) &input2,
                    three = in(reg) &input3,
                    out = in(reg) &mut output,
                    status = in(reg) &mut status,
                    restore = in(reg) &restore,
                    out("xmm0") _, out("xmm1") _, out("xmm2") _,
                )
            }
        };
    }

    match form {
        Form::MulAdd => run!("vfmadd213pd"),
        Form::MulSub => run!("vfmsub213pd"),
        Form::NegMulAdd => run!("vfnmadd213pd"),
        Form::NegMulSub => run!("vfnmsub213pd"),
    }
    (output[0], status & MXCSR_STATUS)
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
}

/// Operands that reach the interesting corners far more often than uniform
/// random bit patterns would.
fn interesting32(rng: &mut Lcg) -> u32 {
    let raw = rng.next();
    match raw % 10 {
        0 => 0,
        1 => 0x8000_0000,
        2 => (raw >> 32) as u32 & 0x007F_FFFF, // subnormal
        3 => 0x7F80_0000 | ((raw >> 32) as u32 & 0x7F), // inf / NaN
        4 => 0xFF80_0000 | ((raw >> 32) as u32 & 0x7F),
        5 => 0x7F7F_FFFF,
        6 => 0x0080_0000,
        7 => 0x3F80_0000,
        _ => (raw >> 16) as u32,
    }
}

fn interesting64(rng: &mut Lcg) -> u64 {
    let raw = rng.next();
    match raw % 10 {
        0 => 0,
        1 => 0x8000_0000_0000_0000,
        2 => (raw >> 12) & 0x000F_FFFF_FFFF_FFFF,
        3 => 0x7FF0_0000_0000_0000 | ((raw >> 20) & 0x7F),
        4 => 0xFFF0_0000_0000_0000 | ((raw >> 20) & 0x7F),
        5 => 0x7FEF_FFFF_FFFF_FFFF,
        6 => 0x0010_0000_0000_0000,
        7 => 0x3FF0_0000_0000_0000,
        _ => raw,
    }
}

struct Policy {
    round: Rounding,
    daz: bool,
    ftz: bool,
}

const POLICIES: &[Policy] = &[
    Policy {
        round: Rounding::NearestEven,
        daz: false,
        ftz: false,
    },
    Policy {
        round: Rounding::TowardZero,
        daz: false,
        ftz: false,
    },
    Policy {
        round: Rounding::TowardPositive,
        daz: false,
        ftz: false,
    },
    Policy {
        round: Rounding::TowardNegative,
        daz: false,
        ftz: false,
    },
    Policy {
        round: Rounding::NearestEven,
        daz: true,
        ftz: false,
    },
    Policy {
        round: Rounding::NearestEven,
        daz: false,
        ftz: true,
    },
    Policy {
        round: Rounding::NearestEven,
        daz: true,
        ftz: true,
    },
];

fn control_for(policy: &Policy) -> (FpControl, u32) {
    let round_bits = rounding_control(policy.round).expect("policy uses an MXCSR-encodable mode");
    let mut extra = round_bits;
    if policy.daz {
        extra |= MXCSR_DAZ;
    }
    if policy.ftz {
        extra |= MXCSR_FTZ;
    }
    (
        FpControl {
            round: policy.round,
            subnormal: SubnormalPolicy {
                flush_inputs: policy.daz,
                flush_outputs: policy.ftz,
            },
            // `vfmadd213ps dst, src2, src3` computes `SRC2 × DEST + SRC3`,
            // and the NaN ranking follows that *arithmetic* order rather than
            // the encoded operand order: the first multiplicand (SRC2) outranks
            // the second (DEST/SRC1), which outranks the addend. Measured, not
            // assumed — ranking SRC1 first is what this sweep first rejected.
            // Arguments here are (src1, src2, src3), so SRC2 is index 1.
            nan: NanPropagation::FirstQuieted {
                priority: [1, 0, 2],
            },
        },
        extra,
    )
}

fn require_fma() -> bool {
    if std::arch::is_x86_feature_detected!("fma") {
        return true;
    }
    // Not a silent pass: an x86-64 host without FMA3 cannot answer the
    // question this file exists to ask.
    eprintln!(
        "softfloat_native: host lacks FMA3, the native differential did not run. \
         The exact-rational corpus in softfloat_ieee.rs still ran."
    );
    false
}

#[test]
fn binary32_matches_native_fma_and_mxcsr() {
    if !require_fma() {
        return;
    }
    let mut rng = Lcg(0x1234_5678_9ABC_DEF0);
    let mut compared = 0_usize;
    for policy in POLICIES {
        let (control, csr_extra) = control_for(policy);
        for form in Form::ALL {
            for _ in 0..20_000 {
                let src1 = interesting32(&mut rng);
                let src2 = interesting32(&mut rng);
                let src3 = interesting32(&mut rng);
                let (native_value, native_status) = native_ps(form, src1, src2, src3, csr_extra);
                // `vfmadd213ps dst, src2, src3` computes `src2 × dst + src3`,
                // so the multiplicands are src1 (the destination) and src2.
                let (model_value, model_status) = fused_multiply_add(
                    FloatFormat::BINARY32,
                    u64::from(src1),
                    u64::from(src2),
                    u64::from(src3),
                    form.signs(),
                    control,
                );
                let context = || {
                    format!(
                        "{form:?} src1={src1:#010x} src2={src2:#010x} src3={src3:#010x} \
                         round={:?} daz={} ftz={}",
                        policy.round, policy.daz, policy.ftz
                    )
                };
                assert_eq!(
                    model_value as u32,
                    native_value,
                    "value mismatch: {}",
                    context()
                );
                assert_eq!(
                    model_status,
                    status_from_mxcsr(native_status),
                    "status mismatch (mxcsr {native_status:#x}): {}",
                    context()
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, POLICIES.len() * 4 * 20_000);
}

#[test]
fn binary64_matches_native_fma_and_mxcsr() {
    if !require_fma() {
        return;
    }
    let mut rng = Lcg(0x0FED_CBA9_8765_4321);
    let mut compared = 0_usize;
    for policy in POLICIES {
        let (control, csr_extra) = control_for(policy);
        for form in Form::ALL {
            for _ in 0..20_000 {
                let src1 = interesting64(&mut rng);
                let src2 = interesting64(&mut rng);
                let src3 = interesting64(&mut rng);
                let (native_value, native_status) = native_pd(form, src1, src2, src3, csr_extra);
                let (model_value, model_status) = fused_multiply_add(
                    FloatFormat::BINARY64,
                    src1,
                    src2,
                    src3,
                    form.signs(),
                    control,
                );
                let context = || {
                    format!(
                        "{form:?} src1={src1:#018x} src2={src2:#018x} src3={src3:#018x} \
                         round={:?} daz={} ftz={}",
                        policy.round, policy.daz, policy.ftz
                    )
                };
                assert_eq!(model_value, native_value, "value mismatch: {}", context());
                assert_eq!(
                    model_status,
                    status_from_mxcsr(native_status),
                    "status mismatch (mxcsr {native_status:#x}): {}",
                    context()
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, POLICIES.len() * 4 * 20_000);
}

/// The specific behaviors this file discovered, pinned as named cases so a
/// regression names the rule it broke rather than a random bit pattern.
#[test]
fn documented_corner_cases_match_native() {
    if !require_fma() {
        return;
    }
    let (control, csr_extra) = control_for(&POLICIES[0]);
    let cases: &[(&str, Form, u32, u32, u32)] = &[
        // A NaN operand suppresses the `0 × ∞` invalid entirely.
        (
            "nan-suppresses-invalid",
            Form::MulAdd,
            0x0000_0000,
            0x7F80_0000,
            0x7FC0_00AA,
        ),
        (
            "invalid-without-nan",
            Form::MulAdd,
            0x0000_0000,
            0x7F80_0000,
            0x3F80_0000,
        ),
        // Negating a term leaves a propagated NaN's sign alone.
        (
            "negated-addend-nan",
            Form::MulSub,
            0x3F80_0000,
            0x4000_0000,
            0x7FC0_0001,
        ),
        (
            "negated-product-nan",
            Form::NegMulAdd,
            0x7FC0_0001,
            0x4000_0000,
            0x3F80_0000,
        ),
        // NaN priority is src1, then src2, then src3.
        (
            "nan-priority-all",
            Form::MulAdd,
            0x7FC0_0001,
            0x7FC0_0002,
            0x7FC0_0003,
        ),
        (
            "nan-priority-src2",
            Form::MulAdd,
            0x3F80_0000,
            0x7FC0_0002,
            0x7FC0_0003,
        ),
        // A signaling operand is quieted and raises invalid.
        (
            "snan-quieted",
            Form::MulAdd,
            0x7F80_0001,
            0x4000_0000,
            0x3F80_0000,
        ),
        // ∞ − ∞ is invalid; ∞ + ∞ is not.
        (
            "inf-minus-inf",
            Form::MulSub,
            0x7F80_0000,
            0x3F80_0000,
            0x7F80_0000,
        ),
        (
            "inf-plus-inf",
            Form::MulAdd,
            0x7F80_0000,
            0x3F80_0000,
            0x7F80_0000,
        ),
        // Exact cancellation, and a subnormal input's lone DE.
        (
            "exact-cancel",
            Form::MulSub,
            0x4000_0000,
            0x4040_0000,
            0x40C0_0000,
        ),
        (
            "subnormal-input",
            Form::MulAdd,
            0x0000_0001,
            0x3F80_0000,
            0x0000_0000,
        ),
        (
            "overflow",
            Form::MulAdd,
            0x7F00_0000,
            0x7F00_0000,
            0x0000_0000,
        ),
        (
            "underflow-to-zero",
            Form::MulAdd,
            0x0080_0000,
            0x0C00_0000,
            0x0000_0000,
        ),
    ];
    for (name, form, src1, src2, src3) in cases {
        let (native_value, native_status) = native_ps(*form, *src1, *src2, *src3, csr_extra);
        let (model_value, model_status) = fused_multiply_add(
            FloatFormat::BINARY32,
            u64::from(*src1),
            u64::from(*src2),
            u64::from(*src3),
            form.signs(),
            control,
        );
        assert_eq!(model_value as u32, native_value, "{name}: value");
        assert_eq!(
            model_status,
            status_from_mxcsr(native_status),
            "{name}: status (mxcsr {native_status:#x})"
        );
    }
}
