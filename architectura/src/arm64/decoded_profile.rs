//! Architecture-local decoded-form admission classes.
//!
//! This module answers a deliberately narrow P1 question: which AArch64
//! semantics profile would be required by one concrete instruction decoded by
//! `farm64`?  It is not a target-independent feature model, and classification
//! does not imply that archsem currently implements the instruction.
//!
//! A decoded *form* is classified rather than a mnemonic.  Several SVE/SME and
//! Advanced SIMD instructions share mnemonics, while farm64 also uses base
//! [`farm64::Feature`] codes for a number of fixed-width vector extensions.
//! Operand register classes and exact arrangements therefore participate in the
//! boundary.

use farm64::{
    Code, Feature, Instruction, Mnemonic, Operand, RegClass, VectorArrangement as Arrangement,
};

/// Semantics profile required by one concrete farm64-decoded AArch64 form.
///
/// Classification retains profile identity independently of implementation.
/// [`crate::arm64::decode::decoder_profile_supported`] admits the fixed-width class
/// and implemented integer byte dot/I8MM encodings within the dot-product class.
/// The FP16 class admits implemented sign, integral-round and scalar-compare encodings.
/// Other forms retain explicit boundaries so a shared mnemonic cannot select
/// fixed-width semantics accidentally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodedFormProfile {
    /// Current scalar and fixed-width Advanced SIMD surface.
    FixedWidth,
    /// Half-precision arithmetic (scalar or fixed-width vector).
    Fp16Arithmetic,
    /// BFloat16 arithmetic/conversion forms.
    BFloat16,
    /// Fixed-width integer or floating-point dot-product family.
    DotProduct,
    /// Fixed-width complex arithmetic (`FCADD`/`FCMLA`).
    Complex,
    /// SVE, SVE2, and their versioned/profile extensions.
    SveSve2,
    /// SME, SME2, ZA, and ZT0 forms.
    Sme,
    /// Fixed-width FP8 arithmetic/conversion forms.
    Fp8,
    /// A farm64 extension or exact form without an admitted operation contract.
    ///
    /// Keeping the feature value makes a decoder update diagnosable while the
    /// stable profile and reason names remain independent of farm64's spelling.
    UnknownExtension(Feature),
}

impl DecodedFormProfile {
    /// Stable machine-readable name for corpus records and diagnostics.
    #[must_use]
    pub const fn stable_name(self) -> &'static str {
        match self {
            Self::FixedWidth => "fixed_width",
            Self::Fp16Arithmetic => "fp16_arithmetic",
            Self::BFloat16 => "bf16",
            Self::DotProduct => "dot_product",
            Self::Complex => "complex",
            Self::SveSve2 => "sve_sve2",
            Self::Sme => "sme",
            Self::Fp8 => "fp8",
            Self::UnknownExtension(_) => "unknown_extension",
        }
    }

    /// Default rejection reason for this class, or `None` for fixed-width.
    /// This is not an admission verdict: implemented forms within an extension
    /// class can be admitted by `decoder_profile_supported`.
    #[must_use]
    pub const fn boundary_reason(self) -> Option<DecodedProfileBoundaryReason> {
        Some(match self {
            Self::FixedWidth => return None,
            Self::Fp16Arithmetic => DecodedProfileBoundaryReason::Fp16Arithmetic,
            Self::BFloat16 => DecodedProfileBoundaryReason::BFloat16,
            Self::DotProduct => DecodedProfileBoundaryReason::DotProduct,
            Self::Complex => DecodedProfileBoundaryReason::Complex,
            Self::SveSve2 => DecodedProfileBoundaryReason::ScalableVector,
            Self::Sme => DecodedProfileBoundaryReason::ScalableMatrix,
            Self::Fp8 => DecodedProfileBoundaryReason::Fp8,
            Self::UnknownExtension(_) => DecodedProfileBoundaryReason::UnknownExtension,
        })
    }
}

/// Why a decoded form lies outside the current fixed-width admission profile.
///
/// This architecture-local boundary is intentionally extensible as Arm adds
/// profiles. Its stable names are suitable for checked-in decoder corpora;
/// callers do not need to parse debug output or farm64's feature names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodedProfileBoundaryReason {
    /// Half-precision arithmetic needs an FP16 semantics profile.
    Fp16Arithmetic,
    /// The form needs a BFloat16 semantics profile.
    BFloat16,
    /// The form needs a dot-product semantics profile.
    DotProduct,
    /// The form needs a complex-arithmetic semantics profile.
    Complex,
    /// The form needs scalable vector/predicate state.
    ScalableVector,
    /// The form needs scalable matrix/tile state.
    ScalableMatrix,
    /// The form needs an FP8 semantics profile.
    Fp8,
    /// farm64 reported an extension this boundary does not yet classify.
    UnknownExtension,
}

impl DecodedProfileBoundaryReason {
    /// Stable machine-readable rejection reason.
    #[must_use]
    pub const fn stable_name(self) -> &'static str {
        match self {
            Self::Fp16Arithmetic => "fp16_arithmetic_profile_unsupported",
            Self::BFloat16 => "bf16_profile_unsupported",
            Self::DotProduct => "dot_product_profile_unsupported",
            Self::Complex => "complex_profile_unsupported",
            // Preserve the existing decoder-corpus reason verbatim.
            Self::ScalableVector => "scalable_vector_profile_unsupported",
            Self::ScalableMatrix => "scalable_matrix_profile_unsupported",
            Self::Fp8 => "fp8_profile_unsupported",
            Self::UnknownExtension => "unknown_extension_profile_unsupported",
        }
    }
}

/// Classify one concrete farm64-decoded instruction for P1 profile admission.
///
/// Shape takes precedence over element format: an FP8 instruction over `Z`
/// registers is SVE, and an FP16 instruction targeting ZA is SME.  Within the
/// fixed-width surface, the extension-specific classes precede the generic
/// half-element check so complex and dot-product forms retain their own profile.
#[must_use]
pub fn classify_decoded_form(instruction: &Instruction) -> DecodedFormProfile {
    if let Some(form) = crate::arm64::decoder_extensions::Form::decode(instruction.word()) {
        return match form {
            crate::arm64::decoder_extensions::Form::Table { .. } => DecodedFormProfile::Sme,
            _ => DecodedFormProfile::FixedWidth,
        };
    }
    let feature = instruction.code().feature();
    if crate::arm64::decode::specification_boundary(instruction.code()).is_some()
        && !is_sve_feature(feature)
        && !is_sme_feature(feature)
    {
        return DecodedFormProfile::UnknownExtension(feature);
    }

    if is_sme_feature(feature)
        || is_sme_code(instruction.code())
        || instruction_operands(instruction).any(operand_is_sme)
    {
        return DecodedFormProfile::Sme;
    }
    if is_sve_feature(feature) || instruction_operands(instruction).any(operand_is_scalable) {
        return DecodedFormProfile::SveSve2;
    }

    // FEAT_LSFE multiplexes ordinary S/D atomic FP, half-precision atomic FP,
    // and BF16 atomics under one farm64 feature tag. Decode shape and the
    // architecturally distinct LDBF*/STBF* spelling must refine that tag before
    // the generic fixed-width feature admission below.
    if feature == Feature::Lsfe {
        let name = instruction.mnemonic().name();
        if name.starts_with("ldbf") || name.starts_with("stbf") {
            return DecodedFormProfile::BFloat16;
        }
        if instruction_operands(instruction).any(operand_has_fixed_half_element) {
            return DecodedFormProfile::Fp16Arithmetic;
        }
    }

    if matches!(feature, Feature::Fp8 | Feature::F8f16mm | Feature::F8f32mm) {
        return DecodedFormProfile::Fp8;
    }
    if feature == Feature::Bf16 {
        return DecodedFormProfile::BFloat16;
    }
    if matches!(feature, Feature::I8mm | Feature::F16f32dot)
        || (feature == Feature::Base && is_fixed_dot_mnemonic(instruction.mnemonic()))
    {
        return DecodedFormProfile::DotProduct;
    }
    if feature == Feature::Base && is_complex_mnemonic(instruction.mnemonic()) {
        return DecodedFormProfile::Complex;
    }

    // These base-ISA widening/narrowing conversions are part of the currently
    // admitted P1 vector-FP tranche.  Their H lanes describe a representation
    // conversion, not FP16 arithmetic.  Match the decoded form exactly so a new
    // shared spelling cannot inherit the exception.
    if is_admitted_fp_width_conversion(instruction) {
        return DecodedFormProfile::FixedWidth;
    }

    if feature == Feature::Fp16
        || matches!(feature, Feature::F16f32mm | Feature::F16mm)
        || (is_known_fixed_feature(feature)
            && is_fp16_arithmetic_mnemonic(instruction.mnemonic())
            && instruction_operands(instruction).any(operand_has_fixed_half_element))
    {
        return DecodedFormProfile::Fp16Arithmetic;
    }

    if is_known_fixed_feature(feature) {
        DecodedFormProfile::FixedWidth
    } else {
        // Feature is non-exhaustive.  New farm64 extensions fail closed until
        // this architecture-local boundary makes an intentional decision.
        DecodedFormProfile::UnknownExtension(feature)
    }
}

fn instruction_operands(instruction: &Instruction) -> impl Iterator<Item = Operand> + '_ {
    (0..instruction.op_count()).map(|index| instruction.op(index))
}

pub(crate) fn is_sme_feature(feature: Feature) -> bool {
    matches!(
        feature,
        Feature::Sme
            | Feature::Sme2
            | Feature::SmeB16b16
            | Feature::SmeF8f32
            | Feature::SmeF8f16
            | Feature::SmeF16f16
            | Feature::SmeMop4
    )
}

// farm64 intentionally tags these SME2 encodings with the shared LUT or
// FAMINMAX extension that owns their numeric primitive. Several forms expose
// only `SveVecGroup` operands, so neither the feature nor operand class alone
// distinguishes them from SVE. Preserve the architectural SME state boundary
// by matching their decoder identity explicitly.
pub(crate) fn is_sme_code(code: Code) -> bool {
    matches!(
        code,
        Code::SmeFamaxMV2
            | Code::SmeFamaxMV4
            | Code::SmeFaminMV2
            | Code::SmeFaminMV4
            | Code::SmeLuti2Zt
            | Code::SmeLuti4Zt
            | Code::SmeLuti6
            | Code::SmeLuti6Consec
            | Code::SmeLuti6Single
            | Code::SmeLuti6Zt
    )
}

pub(crate) fn is_sve_feature(feature: Feature) -> bool {
    matches!(
        feature,
        Feature::Sve
            | Feature::Sve2p1
            | Feature::Sve2p2
            | Feature::Sve2p3
            | Feature::SveAes2
            | Feature::SveB16b16
            | Feature::Lut
    )
}

fn operand_is_sme(operand: Operand) -> bool {
    match operand {
        Operand::Reg { reg, .. } => reg.class() == RegClass::ZtLut,
        Operand::SmeTile { .. }
        | Operand::SmeTileSlice { .. }
        | Operand::SmeZaSlice { .. }
        | Operand::SmeZaMask { .. }
        | Operand::SmeZt0Index { .. } => true,
        _ => false,
    }
}

fn operand_is_scalable(operand: Operand) -> bool {
    match operand {
        Operand::Reg { reg, arr, lane, .. } => {
            reg.is_sve()
                || arr.is_some_and(|arrangement| {
                    arrangement.is_scalable()
                        // farm64 uses `.h`/`.s`/`.d` size arrangements for a
                        // fixed V-register indexed lane as well.  The V class +
                        // lane is therefore an exact fixed-width exception.
                        && !(reg.class() == RegClass::Vector && lane.is_some())
                })
        }
        Operand::MemExt { base, index, .. } => base.is_sve() || index.is_sve(),
        Operand::MultiReg {
            regs,
            count,
            arr,
            lane,
        } => {
            regs.iter()
                .take(usize::from(count))
                .any(|register| register.is_sve())
                || arr.is_some_and(|arrangement| {
                    arrangement.is_scalable()
                        && !(regs
                            .first()
                            .is_some_and(|register| register.class() == RegClass::Vector)
                            && lane.is_some())
                })
        }
        Operand::IndexedElement { .. }
        | Operand::SvePattern(_)
        | Operand::SveMul(_)
        | Operand::ImmSignedDec(_)
        | Operand::SveMem { .. }
        | Operand::SveVecGroup { .. }
        | Operand::PredCounter { .. }
        | Operand::VlMul(_) => true,
        _ => false,
    }
}

fn is_fixed_dot_mnemonic(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::Sdot | Mnemonic::Udot | Mnemonic::Usdot | Mnemonic::Sudot | Mnemonic::Fdot
    )
}

fn is_complex_mnemonic(mnemonic: Mnemonic) -> bool {
    matches!(mnemonic, Mnemonic::Fcadd | Mnemonic::Fcmla)
}

fn is_admitted_fp_width_conversion(instruction: &Instruction) -> bool {
    if instruction.op_count() != 2 {
        return false;
    }

    let destination = instruction.op(0);
    let source = instruction.op(1);
    match (instruction.code(), instruction.mnemonic()) {
        (Code::FcvtlVec, Mnemonic::Fcvtl) => {
            (is_plain_vector(destination, Arrangement::V4S)
                && is_plain_vector(source, Arrangement::V4H))
                || (is_plain_vector(destination, Arrangement::V2D)
                    && is_plain_vector(source, Arrangement::V2S))
        }
        (Code::Fcvtl2Vec, Mnemonic::Fcvtl2) => {
            (is_plain_vector(destination, Arrangement::V4S)
                && is_plain_vector(source, Arrangement::V8H))
                || (is_plain_vector(destination, Arrangement::V2D)
                    && is_plain_vector(source, Arrangement::V4S))
        }
        (Code::FcvtnVec, Mnemonic::Fcvtn) => {
            (is_plain_vector(destination, Arrangement::V4H)
                && is_plain_vector(source, Arrangement::V4S))
                || (is_plain_vector(destination, Arrangement::V2S)
                    && is_plain_vector(source, Arrangement::V2D))
        }
        (Code::Fcvtn2Vec, Mnemonic::Fcvtn2) => {
            (is_plain_vector(destination, Arrangement::V8H)
                && is_plain_vector(source, Arrangement::V4S))
                || (is_plain_vector(destination, Arrangement::V4S)
                    && is_plain_vector(source, Arrangement::V2D))
        }
        _ => false,
    }
}

fn is_plain_vector(operand: Operand, expected: Arrangement) -> bool {
    matches!(
        operand,
        Operand::Reg {
            reg,
            arr: Some(arrangement),
            lane: None,
            shift: None,
            extend: None,
            pred: None,
        } if reg.class() == RegClass::Vector && arrangement == expected
    )
}

fn operand_has_fixed_half_element(operand: Operand) -> bool {
    match operand {
        Operand::Reg { reg, arr, lane, .. } => {
            (reg.class() == RegClass::ScalarFp && reg.width_bits() == 16)
                || (reg.class() == RegClass::Vector
                    && matches!(
                        arr,
                        Some(Arrangement::V2H | Arrangement::V4H | Arrangement::V8H)
                    ))
                || (reg.class() == RegClass::Vector
                    && lane.is_some()
                    && arr == Some(Arrangement::Sh))
        }
        Operand::MultiReg { regs, arr, .. } => {
            regs.first()
                .is_some_and(|register| register.class() == RegClass::Vector)
                && matches!(
                    arr,
                    Some(Arrangement::V2H | Arrangement::V4H | Arrangement::V8H)
                )
        }
        _ => false,
    }
}

fn is_fp16_arithmetic_mnemonic(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::Fabs
            | Mnemonic::Fneg
            | Mnemonic::Fsqrt
            | Mnemonic::Fadd
            | Mnemonic::Fsub
            | Mnemonic::Fmul
            | Mnemonic::Fdiv
            | Mnemonic::Fnmul
            | Mnemonic::Fmadd
            | Mnemonic::Fmsub
            | Mnemonic::Fnmadd
            | Mnemonic::Fnmsub
            | Mnemonic::Fmax
            | Mnemonic::Fmin
            | Mnemonic::Fmaxnm
            | Mnemonic::Fminnm
            | Mnemonic::Fcmp
            | Mnemonic::Fcmpe
            | Mnemonic::Fccmp
            | Mnemonic::Fccmpe
            | Mnemonic::Fcsel
            | Mnemonic::Frinta
            | Mnemonic::Frinti
            | Mnemonic::Frintm
            | Mnemonic::Frintn
            | Mnemonic::Frintp
            | Mnemonic::Frintx
            | Mnemonic::Frintz
            | Mnemonic::Frint32x
            | Mnemonic::Frint32z
            | Mnemonic::Frint64x
            | Mnemonic::Frint64z
            | Mnemonic::Fcvtzs
            | Mnemonic::Fcvtzu
            | Mnemonic::Fcvt
            | Mnemonic::Fcvtl
            | Mnemonic::Fcvtl2
            | Mnemonic::Fcvtn
            | Mnemonic::Fcvtn2
            | Mnemonic::Fcvtas
            | Mnemonic::Fcvtau
            | Mnemonic::Fcvtms
            | Mnemonic::Fcvtmu
            | Mnemonic::Fcvtns
            | Mnemonic::Fcvtnu
            | Mnemonic::Fcvtps
            | Mnemonic::Fcvtpu
            | Mnemonic::Scvtf
            | Mnemonic::Ucvtf
            | Mnemonic::Fabd
            | Mnemonic::Facge
            | Mnemonic::Facgt
            | Mnemonic::Faddp
            | Mnemonic::Fcmeq
            | Mnemonic::Fcmge
            | Mnemonic::Fcmgt
            | Mnemonic::Fcmle
            | Mnemonic::Fcmlt
            | Mnemonic::Famax
            | Mnemonic::Famin
            | Mnemonic::Fmaxnmp
            | Mnemonic::Fmaxnmv
            | Mnemonic::Fmaxp
            | Mnemonic::Fmaxv
            | Mnemonic::Fminnmp
            | Mnemonic::Fminnmv
            | Mnemonic::Fminp
            | Mnemonic::Fminv
            | Mnemonic::Fmla
            | Mnemonic::Fmlal
            | Mnemonic::Fmlal2
            | Mnemonic::Fmls
            | Mnemonic::Fmlsl
            | Mnemonic::Fmlsl2
            | Mnemonic::Fmulx
            | Mnemonic::Frecpe
            | Mnemonic::Frecps
            | Mnemonic::Frecpx
            | Mnemonic::Frsqrte
            | Mnemonic::Frsqrts
            | Mnemonic::Fmmla
    )
}

pub(crate) fn is_known_fixed_feature(feature: Feature) -> bool {
    matches!(
        feature,
        Feature::Base
            | Feature::Lse
            | Feature::PAuth
            | Feature::Mte
            | Feature::Crypto
            | Feature::Tme
            | Feature::Trf
            | Feature::Wfxt
            | Feature::Frintts
            | Feature::Ls64
            | Feature::Xs
            | Feature::Mops
            | Feature::Cssc
            | Feature::Rcpc3
            | Feature::D128
            | Feature::The
            | Feature::Lse128
            | Feature::Lsui
            | Feature::Cpa
            | Feature::Cmpbr
            | Feature::Lsfe
            | Feature::Faminmax
            | Feature::Hbc
            | Feature::PauthLr
            | Feature::Rprfm
            | Feature::Fprcvt
            | Feature::Tchange
            | Feature::Gcs
            | Feature::Chk
            | Feature::Pcdphint
            | Feature::Dgh
            | Feature::Clrbhb
            | Feature::Tev
            | Feature::AppleAmx
            | Feature::Gxf
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use farm64::{Decoder, DecoderOptions};

    fn decode(word: u32) -> Instruction {
        let bytes = word.to_le_bytes();
        let mut decoder = Decoder::new(&bytes, 0x1000, DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert_ne!(instruction.code(), Code::Invalid, "invalid word {word:08x}");
        instruction
    }

    fn assert_profile(word: u32, expected: DecodedFormProfile) {
        let instruction = decode(word);
        assert_eq!(
            classify_decoded_form(&instruction),
            expected,
            "{} ({word:08x})",
            instruction.mnemonic().name()
        );
    }

    #[test]
    fn stable_profile_and_reason_names_are_exact() {
        let cases = [
            (DecodedFormProfile::FixedWidth, "fixed_width", None),
            (
                DecodedFormProfile::Fp16Arithmetic,
                "fp16_arithmetic",
                Some("fp16_arithmetic_profile_unsupported"),
            ),
            (
                DecodedFormProfile::BFloat16,
                "bf16",
                Some("bf16_profile_unsupported"),
            ),
            (
                DecodedFormProfile::DotProduct,
                "dot_product",
                Some("dot_product_profile_unsupported"),
            ),
            (
                DecodedFormProfile::Complex,
                "complex",
                Some("complex_profile_unsupported"),
            ),
            (
                DecodedFormProfile::SveSve2,
                "sve_sve2",
                Some("scalable_vector_profile_unsupported"),
            ),
            (
                DecodedFormProfile::Sme,
                "sme",
                Some("scalable_matrix_profile_unsupported"),
            ),
            (
                DecodedFormProfile::Fp8,
                "fp8",
                Some("fp8_profile_unsupported"),
            ),
            (
                DecodedFormProfile::UnknownExtension(Feature::Lse),
                "unknown_extension",
                Some("unknown_extension_profile_unsupported"),
            ),
        ];

        for (profile, stable_name, reason) in cases {
            assert_eq!(profile.stable_name(), stable_name);
            assert_eq!(
                profile.boundary_reason().map(|value| value.stable_name()),
                reason
            );
        }
    }

    #[test]
    fn fixed_scalar_vector_integer_and_modeled_extensions_remain_fixed() {
        assert_profile(0x9100_0420, DecodedFormProfile::FixedWidth); // ADD X0,X1,#1
        assert_profile(0x1E22_2820, DecodedFormProfile::FixedWidth); // FADD S0,S1,S2
        assert_profile(0x4E62_8420, DecodedFormProfile::FixedWidth); // ADD V0.8H,V1.8H,V2.8H
        assert_profile(0x4E28_4820, DecodedFormProfile::FixedWidth); // AESE V0.16B,V1.16B
        assert_profile(0xF8E1_0062, DecodedFormProfile::FixedWidth); // LDADDAL X1,X2,[X3]
    }

    #[test]
    fn fp16_scalar_vector_and_indexed_arithmetic_is_separate() {
        assert_profile(0x1EED_2AF8, DecodedFormProfile::Fp16Arithmetic); // FADD H24,H23,H13
        assert_profile(0x6ED2_1776, DecodedFormProfile::Fp16Arithmetic); // FABD V22.8H,...
        assert_profile(0x4F29_13F6, DecodedFormProfile::Fp16Arithmetic); // FMLA V22.8H,...,V9.H[2]

        for word in [
            0x1E23_C000, // FCVT H0,S0
            0x1E63_C000, // FCVT H0,D0
            0x1EE2_4000, // FCVT S0,H0
            0x1EE2_C000, // FCVT D0,H0
        ] {
            assert_profile(word, DecodedFormProfile::Fp16Arithmetic);
        }
        for word in [
            0x1E62_4000, // FCVT S0,D0
            0x1E22_C000, // FCVT D0,S0
        ] {
            assert_profile(word, DecodedFormProfile::FixedWidth);
        }
    }

    #[test]
    fn fixed_bf16_dot_complex_and_fp8_forms_keep_distinct_profiles() {
        assert_profile(0x1E63_4041, DecodedFormProfile::BFloat16); // BFCVT H1,S2
        assert_profile(0x0EA1_686B, DecodedFormProfile::BFloat16); // BFCVTN V11.4H,V3.4S

        assert_profile(0x4E8A_94AC, DecodedFormProfile::DotProduct); // SDOT V12.4S,...
        assert_profile(0x4FB3_E310, DecodedFormProfile::DotProduct); // SDOT V16.4S,...,V19.4B[1]

        assert_profile(0x6E47_E437, DecodedFormProfile::Complex); // FCADD V23.8H,...
        assert_profile(0x6F52_302B, DecodedFormProfile::Complex); // FCMLA V11.8H,...,V18.H[0]

        assert_profile(0x0E00_F43E, DecodedFormProfile::Fp8); // FCVTN V30.8B,V1.4S,V0.4S
    }

    #[test]
    fn lsfe_refines_shared_feature_by_numeric_format() {
        for word in [
            0x7C20_039A, // LDFADD H0,H26,[X28]
            0x7CE6_0107, // LDFADDAL H6,H7,[X8]
        ] {
            assert_profile(word, DecodedFormProfile::Fp16Arithmetic);
        }
        for word in [
            0x3C20_0041, // LDBFADD H0,H1,[X2]
            0x3C20_803F, // STBFADD H0,[X1]
            0x3C60_803F, // STBFADDL H0,[X1]
        ] {
            assert_profile(word, DecodedFormProfile::BFloat16);
        }

        // The same extension's ordinary single/double forms remain in the
        // current fixed-width admission profile.
        for word in [
            0xBCA1_0062, // LDFADD S1,S2,[X3]
            0xFC64_03E5, // LDFADD D4,D5,[SP]
        ] {
            assert_profile(word, DecodedFormProfile::FixedWidth);
        }
    }

    #[test]
    fn scalable_shape_wins_over_shared_mnemonic_or_element_profile() {
        assert_profile(0x0495_0000, DecodedFormProfile::SveSve2); // UDIV Z0.S,P0/M,Z0.S,Z0.S
        assert_profile(0x0522_3020, DecodedFormProfile::SveSve2); // TBL Z0.B,{Z1.B},Z2.B
        assert_profile(0xC164_A400, DecodedFormProfile::Sme); // SQDMULH {Z0.H-Z1.H},...,Z4.H
        assert_profile(0x809B_4941, DecodedFormProfile::Sme); // FMOPA ZA.S,P2/M,P5/M,Z10.S,Z27.S
    }

    #[test]
    fn sme_code_identity_wins_over_shared_lut_and_faminmax_features() {
        for code in [
            Code::SmeFamaxMV2,
            Code::SmeFamaxMV4,
            Code::SmeFaminMV2,
            Code::SmeFaminMV4,
            Code::SmeLuti2Zt,
            Code::SmeLuti4Zt,
            Code::SmeLuti6,
            Code::SmeLuti6Consec,
            Code::SmeLuti6Single,
            Code::SmeLuti6Zt,
        ] {
            assert!(is_sme_code(code), "{code:?}");
        }
        assert!(!is_sme_code(Code::FcvtlVec));

        for word in [
            0xC1E4_B148, // SME2 FAMAX multi-vector
            0xC1AC_B14D, // SME2 FAMIN multi-vector
            0xC132_FDE3, // SME2 LUTI6 strided group
            0xC12A_F678, // SME2 LUTI6 consecutive group
            0xC08A_0000, // SME2 LUTI6 via ZT0
        ] {
            assert_profile(word, DecodedFormProfile::Sme);
        }
    }

    #[test]
    fn admitted_vector_fp_width_conversions_do_not_become_fp16_arithmetic() {
        for word in [
            0x0E21_7841, // FCVTL V1.4S,V2.4H
            0x4E21_7841, // FCVTL2 V1.4S,V2.8H
            0x0E21_6841, // FCVTN V1.4H,V2.4S
            0x4E21_6841, // FCVTN2 V1.8H,V2.4S
        ] {
            assert_profile(word, DecodedFormProfile::FixedWidth);
        }
    }
}
