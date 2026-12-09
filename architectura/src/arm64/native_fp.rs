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
    if (insn.aarch64_apple_prsv_implemented()
        && super::apple::prsv::requires_checked_lift(native.word()))
        || (insn.aarch64_apple_afp_minmax_enabled()
            && super::apple::afp_minmax::Operation::decode(native.word()).is_some())
    {
        return None;
    }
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

/// Resolve the architecture-neutral [`NativeOpIdentity`](crate::native_op::NativeOpIdentity)
/// of a decoded fixed-width AArch64 instruction (covering all 31 native FP
/// operations, plus scalar/AdvSIMD bit-manipulation and saturating arithmetic).
#[cfg(feature = "arm64")]
pub fn native_op_for_instruction(
    insn: &super::decode::FarmInsn,
) -> Option<crate::native_op::NativeOpIdentity> {
    use super::decoded_profile::{classify_decoded_form, DecodedFormProfile};
    use crate::native_op::{NativeControlDependency, NativeOpFamily, NativeOpIdentity};
    use architectura_core::InsnView;

    if let Some(fp) = for_instruction(insn) {
        return Some(NativeOpIdentity {
            family: NativeOpFamily::FloatingPoint,
            operation: fp.operation.mnemonic(),
            element_bits: fp.element_bits,
            lanes: fp.lanes,
            control: Some(NativeControlDependency {
                register: super::regmap::REG_FPCR.id,
                mask: fp.fpcr_mask,
            }),
            updates_fp_status: true,
        });
    }

    let native = insn.instruction();
    if !matches!(
        classify_decoded_form(native),
        DecodedFormProfile::FixedWidth | DecodedFormProfile::Fp16Arithmetic
    ) || !super::decode::decoder_profile_supported(native)
    {
        return None;
    }
    let index = super::decode::sem_index(native)?;
    let entry = super::ARM64_SEMANTICS.get(usize::from(index.get()))?;
    let family = match entry.mnemonic {
        "CLZ" | "CNT" | "RBIT" | "REV" | "REV16" | "REV32" | "REV64" => NativeOpFamily::BitManip,
        "SQADD" | "UQADD" | "SQSUB" | "UQSUB" => NativeOpFamily::SaturatingArith,
        _ => return None,
    };
    let (element_bits, lanes) = match insn.vector_shape() {
        Some((element_bits, lanes)) => (element_bits, lanes),
        None => {
            let width = insn.operand_width();
            if width == 0 {
                return None;
            }
            (width, 1)
        }
    };
    Some(NativeOpIdentity {
        family,
        operation: entry.mnemonic,
        element_bits,
        lanes,
        control: None,
        updates_fp_status: false,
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

    #[cfg(feature = "arm64")]
    #[test]
    fn native_op_for_instruction_covers_fp_bitmanip_and_saturating_ops() {
        use crate::arm64::decode::Farm64Decoder;
        use crate::arm64::{A64, ARM64_MANIFEST};
        use crate::native_op::NativeOpFamily;
        use architectura_core::{
            DecodeContext, DecodeFeature, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
        };

        let features = EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let ctx = DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            features,
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let decode = |word: u32| {
            Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &ctx)
                .expect("valid AArch64 encoding")
                .instruction
        };

        // fmaxnm s0, s1, s2
        let fmaxnm = native_op_for_instruction(&decode(0x1e22_6820)).expect("FMAXNM native op");
        assert_eq!(fmaxnm.family, NativeOpFamily::FloatingPoint);
        assert_eq!(fmaxnm.operation, "FMAXNM");
        assert_eq!(fmaxnm.element_bits, 32);
        assert_eq!(fmaxnm.lanes, 1);
        assert_eq!(
            fmaxnm.control.map(|c| c.register),
            Some(crate::arm64::regmap::REG_FPCR.id)
        );
        assert!(fmaxnm.updates_fp_status);

        // clz x0, x1
        let clz = native_op_for_instruction(&decode(0xdac0_1020)).expect("CLZ native op");
        assert_eq!(clz.family, NativeOpFamily::BitManip);
        assert_eq!(clz.operation, "CLZ");
        assert_eq!(clz.element_bits, 64);
        assert_eq!(clz.lanes, 1);
        assert_eq!(clz.control, None);
        assert!(!clz.updates_fp_status);

        // sqadd v0.4s, v1.4s, v2.4s
        let sqadd = native_op_for_instruction(&decode(0x4ea2_0c20)).expect("SQADD native op");
        assert_eq!(sqadd.family, NativeOpFamily::SaturatingArith);
        assert_eq!(sqadd.operation, "SQADD");
        assert_eq!(sqadd.element_bits, 32);
        assert_eq!(sqadd.lanes, 4);
        assert_eq!(sqadd.control, None);
        assert!(!sqadd.updates_fp_status);

        // Plain integer add x0, x1, x2 has no native-op identity.
        assert_eq!(native_op_for_instruction(&decode(0x8b02_0020)), None);
    }
}
