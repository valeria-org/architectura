//! The neutral operation vocabulary.
//!
//! These enums are the "semantic action language" — deliberately *not* any
//! target IR's opcode namespace. They capture *what the hardware does*, not how
//! a specific tool represents it. The set is small (~40 operations) because ISA
//! semantics compose from a compact set of primitives. Each [`IrEmitter`] adapter
//! maps these onto its own opcodes (e.g. `archsem-ir` RTL ops, `LLVMBuild*`, …).
//!
//! Every op enum is `#[non_exhaustive]`: adapters carry a wildcard arm that falls
//! back to [`IrEmitter::intrinsic`], so adding a variant is not a breaking change.
//!
//! [`IrEmitter`]: crate::emitter::IrEmitter
//! [`IrEmitter::intrinsic`]: crate::emitter::IrEmitter::intrinsic

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

macro_rules! vocab_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $variant:ident $(($($t:ty),*))? ),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
        #[non_exhaustive]
        pub enum $name {
            $($(#[$vm])* $variant $(($($t),*))?,)*
        }
    };
}

vocab_enum! {
    /// Integer binary operations. Operands and result share `bits` unless the op
    /// is explicitly widening (`MulWide*`, which returns a double-width result).
    BinOp {
        Add, Sub, Mul,
        UDiv, SDiv, URem, SRem,
        And, Or, Xor,
        /// `a & ~b` (ARM `BIC`).
        AndNot,
        /// `a | ~b` (ARM `ORN`).
        OrNot,
        /// `a ^ ~b` = `~(a ^ b)` (ARM `EON`).
        Xnor,
        /// Logical shift left.
        Shl,
        /// Logical (zero-filling) shift right.
        LShr,
        /// Arithmetic (sign-filling) shift right.
        AShr,
        /// Rotate left.
        Rol,
        /// Rotate right.
        Ror,
        /// Signed minimum (x86 `PMINSB`, ARM `SMIN`).
        SMin,
        /// Signed maximum (x86 `PMAXSB`, ARM `SMAX`).
        SMax,
        /// Unsigned minimum (x86 `PMINUB`, ARM `UMIN`).
        UMin,
        /// Unsigned maximum (x86 `PMAXUB`, ARM `UMAX`).
        UMax,
        // Saturating (NEON, SSE).
        AddSatS, AddSatU, SubSatS, SubSatU,
        /// Widening unsigned multiply — result is double the operand width.
        MulWideU,
        /// Widening signed multiply — result is double the operand width.
        MulWideS,
    }
}

vocab_enum! {
    /// Integer unary operations.
    UnOp {
        Not, Neg,
        /// Population count.
        Popcnt,
        /// Count leading zeros.
        Clz,
        /// Count trailing zeros.
        Ctz,
        /// Byte swap (endianness reversal).
        Bswap,
        /// Bit reversal (ARM64 `RBIT`).
        BitReverse,
    }
}

vocab_enum! {
    /// Integer comparisons — produce a 1-bit result.
    CmpOp {
        Eq, Ne,
        ULt, ULe, UGt, UGe,
        SLt, SLe, SGt, SGe,
    }
}

vocab_enum! {
    /// Floating-point binary operations.
    FpOp {
        Add, Sub, Mul, Div, Min, Max,
        /// IEEE 754 truncated remainder: `a - trunc(a / b) * b`, the sign of
        /// `a`, exact (C `fmod`, CIL `rem` on `F`). Not the round-to-nearest
        /// `remainder` of IEEE §5.3.1, which x87 `FPREM1` computes.
        Rem,
        /// ARM `FMULX`: multiply with the architectural 0×∞ special case
        /// producing signed 2.0 instead of NaN.
        MulX,
        /// IEEE 754-2019 minimumNumber / maximumNumber (ARM `FMINNM`/`FMAXNM`):
        /// like `Min`/`Max` but a quiet-NaN operand returns the *other* (numeric)
        /// operand; only both-NaN yields NaN. Distinct op so it isn't conflated
        /// with the NaN-propagating `Min`/`Max`.
        MinNm, MaxNm,
        /// Fused multiply-add (single rounding). Has no exact mul-then-add
        /// lowering, so it stays a required emitter method.
        Fma,
    }
}

vocab_enum! {
    /// Floating-point unary operations.
    FpUnOp {
        Sqrt, Neg, Abs,
        Round(RoundMode),
        /// x87 `FSIN` / `FSINCOS` sine.
        Sin,
        /// x87 `FCOS` / `FSINCOS` cosine.
        Cos,
        /// x87 `FPTAN` tangent.
        Tan,
        /// x87 `F2XM1`: \(2^{x}-1\).
        Exp2M1,
    }
}

vocab_enum! {
    /// Floating-point comparison predicates (IEEE, quiet). `O*` are ordered
    /// (false if either operand is NaN); `U*` are unordered (true if NaN).
    FpCmp {
        /// Ordered and equal.
        Oeq,
        /// Ordered and not equal.
        One,
        /// Ordered and less-than.
        Olt,
        /// Ordered and less-or-equal.
        Ole,
        /// Ordered and greater-than.
        Ogt,
        /// Ordered and greater-or-equal.
        Oge,
        /// Ordered (neither is NaN).
        Ord,
        /// Unordered (either is NaN).
        Uno,
        /// Unordered or equal.
        Ueq,
        /// Unordered or not equal.
        Une,
    }
}

vocab_enum! {
    /// Atomic read-modify-write operations. `Neg` is two's-complement negation
    /// (`0 - mem`) and `Not` is bitwise complement. `Clr` is bit-clear
    /// (`mem & ~val`, the AArch64 `LDCLR`); `SMax`/`SMin`/`UMax`/`UMin` are the
    /// signed/unsigned min/max the LSE atomics need (the unsuffixed `Min`/`Max`
    /// predate them).
    AtomicOp {
        Add, Sub, And, Or, Xor, Xchg, Neg, Not, Min, Max, Clr, SMax, SMin, UMax, UMin,
        /// Compare, then add when the condition holds (x86 `CMPccXADD`).
        ///
        /// The value operand is a two-lane vector at **twice** the access
        /// width (see [`AtomicOp::value_bits`]): lane 0 (the low half) is the
        /// comparand `c`, lane 1 (the high half) the addend `a`. With `old` the
        /// pre-operation memory value, the condition is evaluated over the
        /// subtraction `old - c` exactly as [`compare_add_condition_holds`]
        /// defines it, and the event stores `old + a` when it holds and `old`
        /// unchanged otherwise. Both outcomes are the same single indivisible
        /// read-modify-write: the store of the unchanged value is still part of
        /// the event. The result, like every other atomic op, is `old`.
        CompareAdd(crate::Cond),
    }
}

impl AtomicOp {
    /// Width of the value operand for an access of `data_bits` bits. Every op
    /// takes a value of the access width except [`AtomicOp::CompareAdd`],
    /// whose value packs the comparand and the addend as two lanes.
    #[must_use]
    pub const fn value_bits(self, data_bits: u16) -> u16 {
        match self {
            Self::CompareAdd(_) => data_bits.saturating_mul(2),
            _ => data_bits,
        }
    }
}

/// Whether `cond` holds over the `bits`-wide subtraction `old - comparand`,
/// the comparison performed by [`AtomicOp::CompareAdd`].
///
/// The predicates are relations between the two operands, not flag-bank reads,
/// so no carry polarity is involved: `ULt` is `old <u comparand`, `SLt` is
/// `old <s comparand`, `Eq` is equality, `Neg`/`Pos` test the sign bit of the
/// difference, `Ovf`/`NoOvf` its two's-complement signed overflow, and
/// `ParityEven`/`ParityOdd` the parity of the difference's low byte (even
/// population count is `ParityEven`). `Always` holds unconditionally.
///
/// Returns `None` when `bits` is outside `1..=64`. Inputs are truncated to
/// `bits`.
#[must_use]
pub fn compare_add_condition_holds(
    cond: crate::Cond,
    old: u64,
    comparand: u64,
    bits: u16,
) -> Option<bool> {
    use crate::Cond;
    if !(1..=64).contains(&bits) {
        return None;
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let sign = 1u64 << (bits - 1);
    let (old, comparand) = (old & mask, comparand & mask);
    let difference = old.wrapping_sub(comparand) & mask;
    let signed = |value: u64| -> i128 {
        if value & sign == 0 {
            i128::from(value)
        } else {
            i128::from(value) - (i128::from(mask) + 1)
        }
    };
    let negative = difference & sign != 0;
    let overflow = (old ^ comparand) & (old ^ difference) & sign != 0;
    let parity_even = (difference & 0xff).count_ones() % 2 == 0;
    Some(match cond {
        Cond::Eq => old == comparand,
        Cond::Ne => old != comparand,
        Cond::ULt => old < comparand,
        Cond::UGe => old >= comparand,
        Cond::ULe => old <= comparand,
        Cond::UGt => old > comparand,
        Cond::SLt => signed(old) < signed(comparand),
        Cond::SGe => signed(old) >= signed(comparand),
        Cond::SLe => signed(old) <= signed(comparand),
        Cond::SGt => signed(old) > signed(comparand),
        Cond::Neg => negative,
        Cond::Pos => !negative,
        Cond::Ovf => overflow,
        Cond::NoOvf => !overflow,
        Cond::ParityEven => parity_even,
        Cond::ParityOdd => !parity_even,
        Cond::Always => true,
    })
}

vocab_enum! {
    /// Cross-lane reduction kind — folds every lane of a vector to a scalar
    /// (NEON `ADDV`/`SMAXV`/`UMAXV`/`SMINV`/`UMINV`). Signed/unsigned selects the
    /// comparison for the min/max folds.
    ReduceKind {
        Add,
        SMax, UMax,
        SMin, UMin,
    }
}

/// Rounding mode for FP operations. `Dynamic` defers to the architectural
/// floating-point control register (MXCSR / FPCR / FCSR / x87 FPCW); consumers
/// that model it thread that register as an explicit input.
///
/// `Dynamic` defers to the *whole* control register named by the operation's
/// [`RoundSrc`](crate::RoundSrc), not to a rounding-mode field sliced out of it.
/// Where that register controls more of the result than the IEEE mode — x87
/// FPCW, whose PC field narrows the significand to single or double precision
/// as well as selecting a rounding direction with RC — resolving `Dynamic`
/// means applying all of it. A consumer that reads only the mode field is
/// under-implementing the contract.
///
/// [`RoundSrc`]: crate::RoundSrc
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RoundMode {
    #[default]
    Dynamic,
    /// To nearest, with halfway cases rounded away from zero.
    NearestAway,
    /// To nearest, with halfway cases rounded to the even significand.
    Nearest,
    /// Toward zero (truncate).
    Zero,
    /// Toward +∞.
    Up,
    /// Toward −∞.
    Down,
    /// Round to odd (also called *jamming*): an inexact finite result has its
    /// least-significant retained significand bit forced to one. This is the
    /// architecturally fixed narrowing mode used by AArch64 `FCVTXN`.
    Odd,
}

/// Memory ordering for [`IrEmitter::fence`] and atomics.
///
/// [`IrEmitter::fence`]: crate::emitter::IrEmitter::fence
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemOrdering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    #[default]
    SeqCst,
}

/// IEEE-754 exception flags raised by one floating-point operation.
///
/// This is the neutral layout carried by the optional `status` output of
/// [`MicroOpRef::FpBinOpEx`] — today the only micro-op with a `status` slot.
/// It is deliberately **not** any architecture's status-register layout: MXCSR
/// orders its bits `IE DE ZE OE UE PE` and AArch64 `FPSR` orders them
/// `IOC DZC OFC UFC IXC … IDC`. An architecture program that folds this status
/// into its own register permutes the bits explicitly, so the mapping is visible
/// in the program rather than implied by a coincidence of layouts.
///
/// Bits 0-4 are the five exceptions IEEE 754-2019 §7 defines. Bit 5 records
/// that an *input* was subnormal, which IEEE does not define but which both
/// x86 (`MXCSR.DE`) and AArch64 (`FPSR.IDC`) raise.
///
/// **Not yet bound by any architecture.** Every shipped program passes
/// `status: None`, and Asem has no surface syntax for binding the slot, so no
/// backend currently folds these flags into MXCSR or FPSR. The type and the slot
/// are the agreed shape for that work, not a description of what the tree does:
/// treat a `None` status as "this program does not model FP exception status",
/// which is why the x86 FP routes carry `MISSING_FLAG_DETAIL`.
///
/// [`MicroOpRef::FpBinOpEx`]: crate::vm::MicroOpRef::FpBinOpEx
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FpExceptionFlags(u32);

impl FpExceptionFlags {
    /// No exception was raised.
    pub const NONE: Self = Self(0);
    /// An operand made the operation undefined (`0 × ∞`, `∞ − ∞`, an sNaN
    /// operand, `sqrt` of a negative). The result is a quiet NaN.
    pub const INVALID: Self = Self(1 << 0);
    /// An exact infinite result from finite operands (`x / 0`).
    pub const DIVIDE_BY_ZERO: Self = Self(1 << 1);
    /// The rounded result exceeded the format's largest finite magnitude.
    pub const OVERFLOW: Self = Self(1 << 2);
    /// The result was both tiny and inexact. Tininess is detected *after*
    /// rounding, which is what x86 and AArch64 both specify; the alternative
    /// IEEE option (before rounding) is not expressible in this flag alone.
    pub const UNDERFLOW: Self = Self(1 << 3);
    /// The rounded result differed from the exact mathematical result.
    pub const INEXACT: Self = Self(1 << 4);
    /// At least one input operand was subnormal and was not flushed.
    pub const SUBNORMAL_INPUT: Self = Self(1 << 5);
    /// Every flag this vocabulary defines.
    pub const ALL: Self = Self((1 << 6) - 1);

    /// Truncate an arbitrary bit pattern to the defined flags.
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Accumulate `other` into `self` — the per-lane reduction a packed
    /// operation performs when it reports one status for the whole vector.
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl fmt::Debug for FpExceptionFlags {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return formatter.write_str("FpExceptionFlags(NONE)");
        }
        let mut first = true;
        formatter.write_str("FpExceptionFlags(")?;
        for (flag, name) in [
            (Self::INVALID, "INVALID"),
            (Self::DIVIDE_BY_ZERO, "DIVIDE_BY_ZERO"),
            (Self::OVERFLOW, "OVERFLOW"),
            (Self::UNDERFLOW, "UNDERFLOW"),
            (Self::INEXACT, "INEXACT"),
            (Self::SUBNORMAL_INPUT, "SUBNORMAL_INPUT"),
        ] {
            if self.contains(flag) {
                if !first {
                    formatter.write_str("|")?;
                }
                formatter.write_str(name)?;
                first = false;
            }
        }
        formatter.write_str(")")
    }
}
