//! Native identities for the fixed-width AArch64 FP programs with revision-1
//! effects markers. A backend can lower the *whole decoded instruction* under
//! equivalent guest FP controls, including cumulative FPSR and ordered traps.
//! The program is the executable reference for that same operation.

use super::programs;
use architectura_core::SemProgram;

macro_rules! fp_operations {
    ($($op:ident => $name:ident),+ $(,)?) => {
        /// Architectural operation of a fixed-width semantic program row.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[non_exhaustive]
        pub enum Operation { $($op),+ }

        impl Operation {
            #[cfg(feature = "arm64")]
            fn decoded(mnemonic: farm64::Mnemonic) -> Option<Self> {
                match mnemonic {
                    $(farm64::Mnemonic::$op => Some(Self::$op),)+
                    _ => None,
                }
            }

            /// Look up the fixed-width program for a semantic-table mnemonic.
            /// Use the decoder's `native_fp::for_instruction` query for forms
            /// sharing a mnemonic with SVE.
            pub fn for_row(mnemonic: &str) -> Option<Self> {
                match mnemonic {
                    $(stringify!($name) => Some(Self::$op),)+
                    _ => None,
                }
            }

            pub const fn mnemonic(self) -> &'static str {
                match self { $(Self::$op => stringify!($name)),+ }
            }

            pub fn reference_program(self) -> &'static SemProgram {
                match self { $(Self::$op => &programs::$name),+ }
            }
        }
    };
}

fp_operations! {
    Frinta => FRINTA,
    Frinti => FRINTI,
    Frintm => FRINTM,
    Frintn => FRINTN,
    Frintp => FRINTP,
    Frintx => FRINTX,
    Frintz => FRINTZ,
    Fjcvtzs => FJCVTZS,
    Fmin => FMIN,
    Fmax => FMAX,
    Fminnm => FMINNM,
    Fmaxnm => FMAXNM,
    Fminp => FMINP,
    Fmaxp => FMAXP,
    Fminnmp => FMINNMP,
    Fmaxnmp => FMAXNMP,
    Fminv => FMINV,
    Fmaxv => FMAXV,
    Fminnmv => FMINNMV,
    Fmaxnmv => FMAXNMV,
    Fcmp => FCMP,
    Fcmpe => FCMPE,
    Fccmp => FCCMP,
    Fccmpe => FCCMPE,
    Fcmeq => FCMEQ,
    Fcmgt => FCMGT,
    Fcmge => FCMGE,
    Fcmle => FCMLE,
    Fcmlt => FCMLT,
    Facge => FACGE,
    Facgt => FACGT,
}

/// The complete native instruction. The encoding retains its registers,
/// immediate operands, arrangement and (for FCCMP and FCCMPE) condition and NZCV.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeFpInstruction {
    pub operation: Operation,
    pub encoding: u32,
    /// Width of one floating-point input element.
    pub element_bits: u16,
    /// Elements per input register (including pairwise and across-lane sources).
    pub lanes: u16,
    /// Architectural FPCR bits the form can consult for its value, cumulative
    /// status or traps. AFP controls are effective according to guest FEAT_AFP.
    /// SME streaming/full-A64 state can suppress merging and underflow traps.
    pub fpcr_mask: u32,
}

const FIZ: u32 = 1;
const AH: u32 = 1 << 1;
const NEP: u32 = 1 << 2;
const IOE: u32 = 1 << 8;
const UFE: u32 = 1 << 11;
const IXE: u32 = 1 << 12;
const IDE: u32 = 1 << 15;
const FZ16: u32 = 1 << 19;
const RMODE: u32 = 3 << 22;
const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;

impl Operation {
    pub(super) const fn entry(self) -> architectura_core::SemEntry {
        use architectura_core::{FlagBehavior, OpKind, Pattern, SemEntry};
        // FCMLT and FCMLE compare only against zero. FJCVTZS always reads Dn.
        let zero_only = matches!(self, Self::Fcmlt | Self::Fcmle);
        let mut control_mask = self.fpcr_mask(64, true, zero_only);
        if !matches!(self, Self::Fjcvtzs) {
            control_mask |= self.fpcr_mask(16, true, zero_only);
        }
        SemEntry::sem(
            self.mnemonic(),
            Pattern::Native,
            OpKind::NativeFp {
                control_register: super::regmap::REG_FPCR.id,
                control_mask,
            },
            FlagBehavior::None,
        )
    }

    /// FPCR dependencies for a legal form of this row. `scalar` identifies a
    /// scalar operation, and `compare_zero` identifies a mask compare with #0.
    pub const fn fpcr_mask(self, element_bits: u16, scalar: bool, compare_zero: bool) -> u32 {
        use Operation::*;
        let half = element_bits == 16;
        let common = IOE | if half { FZ16 } else { FZ | FIZ | AH | IDE };
        let merge = if scalar { NEP } else { 0 };
        let round = AH | DN | merge;
        let minmax = AH | DN | UFE;
        // With half precision, FZ16 already flushes the inputs. The NM
        // output flush can raise IXC independently only in single/double.
        let nm_inexact = if half { 0 } else { IXE };
        common
            | match self {
                Frinta | Frintm | Frintn | Frintp | Frintz => round,
                Frinti => round | RMODE,
                Frintx => round | RMODE | IXE,
                Fjcvtzs => IXE,
                Fmin | Fmax => minmax | merge,
                Fminnm | Fmaxnm => minmax | nm_inexact | merge,
                Fminp | Fmaxp | Fminv | Fmaxv => minmax,
                Fminnmp | Fmaxnmp | Fminnmv | Fmaxnmv => minmax | nm_inexact,
                Fcmp | Fcmpe | Fccmp | Fccmpe => 0,
                Fcmeq | Fcmgt | Fcmge | Fcmle | Fcmlt | Facge | Facgt => {
                    if compare_zero {
                        0
                    } else {
                        merge
                    }
                }
            }
    }
}

/// Resolve the native identity of a decoded scalar or Advanced SIMD form.
#[cfg(feature = "arm64")]
pub fn for_instruction(insn: &super::decode::FarmInsn) -> Option<NativeFpInstruction> {
    use super::decoded_profile::{classify_decoded_form, DecodedFormProfile};
    use architectura_core::{InsnView, OperandView};

    let native = insn.instruction();
    let operation = Operation::decoded(native.mnemonic())?;
    if !matches!(
        classify_decoded_form(native),
        DecodedFormProfile::FixedWidth | DecodedFormProfile::Fp16Arithmetic
    ) || !super::decode::decoder_profile_supported(native)
    {
        return None;
    }
    let shape = insn.vector_shape();
    let (element_bits, lanes) = match (shape, operation) {
        (Some(shape), _) => shape,
        (None, Operation::Fjcvtzs) => (64, 1),
        (None, _) => (insn.operand_width(), 1),
    };
    let compare_zero =
        insn.operand_count() > 2 && matches!(insn.operand(2), OperandView::Immediate(_));
    Some(NativeFpInstruction {
        operation,
        encoding: native.word(),
        element_bits,
        lanes,
        fpcr_mask: operation.fpcr_mask(element_bits, shape.is_none(), compare_zero),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::OpKind;

    #[test]
    fn native_fp_rows_select_their_integer_reference_program() {
        let mut count = 0;
        for entry in crate::arm64::ARM64_SEMANTICS {
            let operation = Operation::for_row(entry.mnemonic);
            assert_eq!(
                operation.is_some(),
                matches!(entry.op, OpKind::NativeFp { .. }),
                "{}",
                entry.mnemonic
            );
            if let Some(op) = operation {
                assert!(
                    core::ptr::eq(
                        op.reference_program(),
                        programs::program_for(entry.mnemonic).unwrap()
                    ),
                    "{}",
                    entry.mnemonic
                );
                count += 1;
            }
        }
        assert_eq!(count, 31);
    }

    #[test]
    fn row_masks_cover_the_supported_input_widths_and_operand_forms() {
        for (op, control_mask) in [
            (Operation::Frintx, 0x03c8_9107), // H/S/D, scalar merge, dynamic rounding, IXE
            (Operation::Fjcvtzs, 0x0100_9103), // D input
            (Operation::Fcmeq, 0x0108_8107),  // scalar register form can merge
            (Operation::Fcmlt, 0x0108_8103),  // compare against zero
            (Operation::Fmaxnmp, 0x0308_9903), // pairwise H/S/D
        ] {
            assert_eq!(
                op.entry().op,
                OpKind::NativeFp {
                    control_register: crate::arm64::regmap::REG_FPCR.id,
                    control_mask,
                }
            );
        }
    }
}
