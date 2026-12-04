//! Decoded-form selection for the SVE/SVE2 integer, permute, widening and
//! checked-pointer forms authored in `semantics/arm64/sve_integer.asem`.
//!
//! Selection uses the decoder Code, the mnemonic where one Code carries
//! several operations, and the governing predicate's /Z qualifier, never a
//! mnemonic shared with NEON. The generated programs carry their stable
//! `aarch64.sve.<code>.<m|z>` identities.
use architectura_core::vm::MicroOpRef as M;
#[cfg(feature = "arm64")]
use architectura_core::InsnView;
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
use farm64::{Code, Instruction, Operand, PredQual};

use crate::arm64::programs::sve_integer as generated;

/// Guest access/trap policy remains a narrow partial boundary.
pub fn fidelity() -> architectura_core::SemanticFidelity {
    architectura_core::SemanticFidelity::coverage_claim(
        architectura_core::CoverageLabel::Partial,
        architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE
            .union(architectura_core::FidelityReasons::MISSING_FAULT_DETAIL),
    )
    .with_choice_kinds(architectura_core::ChoiceKinds::CONSTRAINED_UNPREDICTABLE)
}
pub fn program_fidelity(program: &SemProgram) -> architectura_core::SemanticFidelity {
    let mut claim = match program.explicit_identity() {
        Some("aarch64.smstart") => crate::arm64::sme::fidelity("SMSTART"),
        Some("aarch64.smstop") => crate::arm64::sme::fidelity("SMSTOP"),
        _ => fidelity(),
    };
    let mut kinds = architectura_core::ChoiceKinds::NONE;
    let mut flags = false;
    let mut fp_status = false;
    let mut memory = false;
    let mut opaque_facets = architectura_core::ObservableFacets::NONE;
    let mut slices = vec![program.ops];
    while let Some(ops) = slices.pop() {
        for op in ops {
            match op {
                M::Load { .. }
                | M::LoadTry { .. }
                | M::LoadCond { .. }
                | M::LoadContract { .. }
                | M::LoadContractCond { .. }
                | M::Store { .. }
                | M::StoreCond { .. }
                | M::StoreContract { .. }
                | M::StoreContractCond { .. }
                | M::StructuredLoad { .. }
                | M::StructuredStore { .. } => memory = true,
                M::WriteFlag { .. } => flags = true,
                M::WriteReg {
                    reg: architectura_core::vm::RegRef::Named(id),
                    ..
                } if *id == crate::arm64::regmap::REG_FPSR.id => fp_status = true,
                M::OpaqueIntrinsic {
                    descriptor: architectura_core::OpaqueIntrinsicTemplateRef::Borrowed(spec),
                    ..
                } => {
                    opaque_facets = opaque_facets.union(spec.fidelity.facets);
                    kinds = kinds.union(spec.fidelity.choice_kinds);
                }
                M::Choice { request, .. } => {
                    kinds = kinds.union(architectura_core::ChoiceKinds::from_kind(request.kind))
                }
                M::Unroll { body, .. } | M::VLoop { body, .. } => slices.push(body),
                M::StaticIf { then, els, .. } => {
                    slices.push(then);
                    slices.push(els);
                }
                _ => {}
            }
        }
    }
    claim.choice_kinds = kinds;
    claim.determinism = if kinds.is_empty() {
        architectura_core::DeterminismClass::Deterministic
    } else {
        architectura_core::DeterminismClass::ArchitecturalChoice
    };
    claim.facets = architectura_core::ObservableFacets::REGISTERS
        .union(architectura_core::ObservableFacets::FAULTS)
        .union(architectura_core::ObservableFacets::EXTERNAL)
        .union(opaque_facets);
    if flags {
        claim.facets = claim
            .facets
            .union(architectura_core::ObservableFacets::FLAGS);
    }
    if memory {
        claim.facets = claim
            .facets
            .union(architectura_core::ObservableFacets::MEMORY);
    }
    if fp_status {
        claim.facets = claim
            .facets
            .union(architectura_core::ObservableFacets::FP_STATUS);
    }
    claim
}
/// The generated route of a decoder-native SVE integer instruction.
#[cfg(feature = "arm64")]
fn route(insn: &Instruction) -> Option<&'static str> {
    use Code::*;
    let name = insn.mnemonic().name();
    let zeroing = matches!(
        insn.op(1),
        Operand::Reg {
            pred: Some(PredQual::Zeroing),
            ..
        }
    );
    Some(match insn.code() {
        RevdZPZ => "REVD.zpz",
        SveAddZzz => "ADD.zzz",
        SveSubZzz => "SUB.zzz",
        SveSqaddZzz => "SQADD.zzz",
        SveUqaddZzz => "UQADD.zzz",
        SveSqsubZzz => "SQSUB.zzz",
        SveUqsubZzz => "UQSUB.zzz",
        SveMulZzz => match name {
            "mul" => "MUL.zzz",
            "sqdmulh" => "SQDMULH.mul_zzz",
            "sqrdmulh" => "SQRDMULH.mul_zzz",
            _ => return None,
        },
        SveSmulhZzz => "SMULH.zzz",
        SveUmulhZzz => "UMULH.zzz",
        SvePmulZzz => "PMUL.zzz",
        SveAndZzz => "AND.zzz",
        SveOrrZzz => "ORR.zzz",
        SveEorZzz => "EOR.zzz",
        SveBicZzz => "BIC.zzz",
        SveMovZzz => "MOV.zzz",
        SveAddZpzz => "ADD.zpzz",
        SveSubZpzz => "SUB.zpzz",
        SveSubrZpzz => "SUBR.zpzz",
        SveMulZpzz => "MUL.zpzz",
        SveSmaxZpzz => "SMAX.zpzz",
        SveUmaxZpzz => "UMAX.zpzz",
        SveSminZpzz => "SMIN.zpzz",
        SveUminZpzz => "UMIN.zpzz",
        SveSabdZpzz => "SABD.zpzz",
        SveUabdZpzz => "UABD.zpzz",
        SveSdivZpzz => "SDIV.zpzz",
        SveUdivZpzz => "UDIV.zpzz",
        SveSdivrZpzz => "SDIVR.zpzz",
        SveUdivrZpzz => "UDIVR.zpzz",
        SveSmulhZpzz => "SMULH.zpzz",
        SveUmulhZpzz => "UMULH.zpzz",
        SveAndZpzz => "AND.zpzz",
        SveOrrZpzz => "ORR.zpzz",
        SveEorZpzz => "EOR.zpzz",
        SveBicZpzz => "BIC.zpzz",
        SveMlaZpzzz => "MLA.zpzzz",
        SveMlsZpzzz => "MLS.zpzzz",
        SveMadZpzzz => "MAD.zpzzz",
        SveMsbZpzzz => "MSB.zpzzz",
        SveAbsZpz => governed(zeroing, "ABS.zpz", "ABS.zpz.z"),
        SveNegZpz => governed(zeroing, "NEG.zpz", "NEG.zpz.z"),
        SveCntZpz => governed(zeroing, "CNT.zpz", "CNT.zpz.z"),
        SveClsZpz => governed(zeroing, "CLS.zpz", "CLS.zpz.z"),
        SveClzZpz => governed(zeroing, "CLZ.zpz", "CLZ.zpz.z"),
        SveCnotZpz => governed(zeroing, "CNOT.zpz", "CNOT.zpz.z"),
        SveNotZpz => governed(zeroing, "NOT.zpz", "NOT.zpz.z"),
        SveRbitZpz => governed(zeroing, "RBIT.zpz", "RBIT.zpz.z"),
        SveSxtbZpz => governed(zeroing, "SXTB.zpz", "SXTB.zpz.z"),
        SveSxthZpz => governed(zeroing, "SXTH.zpz", "SXTH.zpz.z"),
        SveSxtwZpz => governed(zeroing, "SXTW.zpz", "SXTW.zpz.z"),
        SveUxtbZpz => governed(zeroing, "UXTB.zpz", "UXTB.zpz.z"),
        SveUxthZpz => governed(zeroing, "UXTH.zpz", "UXTH.zpz.z"),
        SveUxtwZpz => governed(zeroing, "UXTW.zpz", "UXTW.zpz.z"),
        SveAndZi => "AND.zi",
        SveOrrZi => "ORR.zi",
        SveEorZi => "EOR.zi",
        SveDupmZi => "DUPM.zi",
        SveAddZi => "ADD.zi",
        SveSubZi => "SUB.zi",
        SveSubrZi => "SUBR.zi",
        SveSqaddZi => "SQADD.zi",
        SveUqaddZi => "UQADD.zi",
        SveSqsubZi => "SQSUB.zi",
        SveUqsubZi => "UQSUB.zi",
        SveSmaxZi => "SMAX.zi",
        SveUmaxZi => "UMAX.zi",
        SveSminZi => "SMIN.zi",
        SveUminZi => "UMIN.zi",
        SveMulZi => "MUL.zi",
        SveAsrZi => "ASR.zi",
        SveLsrZi => "LSR.zi",
        SveLslZi => "LSL.zi",
        SveAsrZpzi => match name {
            "asr" => "ASR.zpzi",
            "srshr" => "SRSHR.asr_zpzi",
            _ => return None,
        },
        SveLsrZpzi => match name {
            "lsr" => "LSR.zpzi",
            "urshr" => "URSHR.lsr_zpzi",
            _ => return None,
        },
        SveLslZpzi => match name {
            "lsl" => "LSL.zpzi",
            "sqshl" => "SQSHL.lsl_zpzi",
            "sqshlu" => "SQSHLU.lsl_zpzi",
            "uqshl" => "UQSHL.lsl_zpzi",
            _ => return None,
        },
        SveAsrdZpzi => "ASRD.zpzi",
        SveAsrZpzz => "ASR.zpzz",
        SveLsrZpzz => "LSR.zpzz",
        SveLslZpzz => "LSL.zpzz",
        SveAsrrZpzz => "ASRR.zpzz",
        SveLsrrZpzz => "LSRR.zpzz",
        SveLslrZpzz => "LSLR.zpzz",
        SveAsrWide => "ASR.wide",
        SveLsrWide => "LSR.wide",
        SveLslWide => "LSL.wide",
        SveAsrWidePred => "ASR.wide_pred",
        SveLsrWidePred => "LSR.wide_pred",
        SveLslWidePred => "LSL.wide_pred",
        SveMovprfxZpz => governed(zeroing, "MOVPRFX.zpz", "MOVPRFX.zpz.z"),
        SveMovprfxZz => "MOVPRFX.zz",
        SveIndexImmImm => "INDEX.imm_imm",
        SveIndexIr => "INDEX.ir",
        SveIndexRi => "INDEX.ri",
        SveIndexRr => "INDEX.rr",
        SveDupImm => "MOV.dup_imm",
        SveDupScalar => "MOV.dup_scalar",
        SveDupIdx => "MOV.dup_idx",
        SveCpyImmMerge => "MOV.cpy_imm_merge",
        SveCpyImmZero => "MOV.cpy_imm_zero",
        SveCpyScalar => "MOV.cpy_scalar",
        SveCpyVec => "MOV.cpy_vec",
        SveSelZpzz => match name {
            "mov" => "MOV.sel_zpzz",
            "sel" => "SEL.zpzz",
            _ => return None,
        },
        SveInsrScalar => "INSR.scalar",
        SveInsrVec => "INSR.vec",
        SveAdrSameScaled => "ADR.same_scaled",
        SveAdrSxtw => "ADR.sxtw",
        SveAdrUxtw => "ADR.uxtw",
        SveSdot => "SDOT.sve",
        SveUdot => "UDOT.sve",
        SveSdotIdx => "SDOT.idx",
        SveUdotIdx => "UDOT.idx",
        SveSdotH => "SDOT.h",
        SveUdotH => "UDOT.h",
        SveSdotHIdx => "SDOT.h_idx",
        SveUdotHIdx => "UDOT.h_idx",
        SveAddptPred => "ADDPT.pred",
        SveSubptPred => "SUBPT.pred",
        SveAddptUnpred => "ADDPT.unpred",
        SveSubptUnpred => "SUBPT.unpred",
        SveSqrdmlah => "SQRDMLAH.sve",
        SveSqrdmlsh => "SQRDMLSH.sve",
        SveSqrdmlahIdx => "SQRDMLAH.idx",
        SveSqrdmlshIdx => "SQRDMLSH.idx",
        SveMulIdx => "MUL.idx",
        SveMlaIdx => "MLA.idx",
        SveMlsIdx => "MLS.idx",
        SveSqdmulhIdx => "SQDMULH.idx",
        SveSqrdmulhIdx => "SQRDMULH.idx",
        SveMulLong => match name {
            "smullb" => "SMULLB.mul_long",
            "smullt" => "SMULLT.mul_long",
            "umullb" => "UMULLB.mul_long",
            "umullt" => "UMULLT.mul_long",
            _ => return None,
        },
        SveMulLongIdx => match name {
            "smullb" => "SMULLB.mul_long_idx",
            "smullt" => "SMULLT.mul_long_idx",
            "umullb" => "UMULLB.mul_long_idx",
            "umullt" => "UMULLT.mul_long_idx",
            _ => return None,
        },
        SveMlaLong => match name {
            "smlalb" => "SMLALB.mla_long",
            "smlalt" => "SMLALT.mla_long",
            "smlslb" => "SMLSLB.mla_long",
            "smlslt" => "SMLSLT.mla_long",
            "umlalb" => "UMLALB.mla_long",
            "umlalt" => "UMLALT.mla_long",
            "umlslb" => "UMLSLB.mla_long",
            "umlslt" => "UMLSLT.mla_long",
            _ => return None,
        },
        SveMlaLongIdx => match name {
            "smlalb" => "SMLALB.mla_long_idx",
            "smlalt" => "SMLALT.mla_long_idx",
            "smlslb" => "SMLSLB.mla_long_idx",
            "smlslt" => "SMLSLT.mla_long_idx",
            "umlalb" => "UMLALB.mla_long_idx",
            "umlalt" => "UMLALT.mla_long_idx",
            "umlslb" => "UMLSLB.mla_long_idx",
            "umlslt" => "UMLSLT.mla_long_idx",
            _ => return None,
        },
        SveAbdLong => match name {
            "sabdlb" => "SABDLB.abd_long",
            "sabdlt" => "SABDLT.abd_long",
            "uabdlb" => "UABDLB.abd_long",
            "uabdlt" => "UABDLT.abd_long",
            _ => return None,
        },
        SveAddLong => match name {
            "saddlb" => "SADDLB.add_long",
            "saddlt" => "SADDLT.add_long",
            "ssublb" => "SSUBLB.add_long",
            "ssublt" => "SSUBLT.add_long",
            "uaddlb" => "UADDLB.add_long",
            "uaddlt" => "UADDLT.add_long",
            "usublb" => "USUBLB.add_long",
            "usublt" => "USUBLT.add_long",
            _ => return None,
        },
        SveAddLongBt => match name {
            "saddlbt" => "SADDLBT.add_long_bt",
            "ssublbt" => "SSUBLBT.add_long_bt",
            "ssubltb" => "SSUBLTB.add_long_bt",
            _ => return None,
        },
        SveAddWide => match name {
            "saddwb" => "SADDWB.add_wide",
            "saddwt" => "SADDWT.add_wide",
            "ssubwb" => "SSUBWB.add_wide",
            "ssubwt" => "SSUBWT.add_wide",
            "uaddwb" => "UADDWB.add_wide",
            "uaddwt" => "UADDWT.add_wide",
            "usubwb" => "USUBWB.add_wide",
            "usubwt" => "USUBWT.add_wide",
            _ => return None,
        },
        SveAbaLong => match name {
            "sabalb" => "SABALB.aba_long",
            "sabalt" => "SABALT.aba_long",
            "uabalb" => "UABALB.aba_long",
            "uabalt" => "UABALT.aba_long",
            _ => return None,
        },
        SveAddCarryLong => match name {
            "adclb" => "ADCLB.add_carry_long",
            "adclt" => "ADCLT.add_carry_long",
            "sbclb" => "SBCLB.add_carry_long",
            "sbclt" => "SBCLT.add_carry_long",
            _ => return None,
        },
        SveCadd => "CADD.sve",
        SveSqcadd => "SQCADD.sve",
        SveAdalp => match name {
            "sadalp" => "SADALP.adalp",
            "uadalp" => "UADALP.adalp",
            _ => return None,
        },
        SveShiftAccum => match name {
            "srsra" => "SRSRA.shift_accum",
            "ssra" => "SSRA.shift_accum",
            "ursra" => "URSRA.shift_accum",
            "usra" => "USRA.shift_accum",
            _ => return None,
        },
        SveShiftInsert => match name {
            "sli" => "SLI.shift_insert",
            "sri" => "SRI.shift_insert",
            _ => return None,
        },
        SveShiftLongImm => match name {
            "sshllb" => "SSHLLB.shift_long_imm",
            "sshllt" => "SSHLLT.shift_long_imm",
            "ushllb" => "USHLLB.shift_long_imm",
            "ushllt" => "USHLLT.shift_long_imm",
            _ => return None,
        },
        SveBitPerm => match name {
            "bdep" => "BDEP.bit_perm",
            "bext" => "BEXT.bit_perm",
            "bgrp" => "BGRP.bit_perm",
            _ => return None,
        },
        SveEorInterleave => match name {
            "eorbt" => "EORBT.eor_interleave",
            "eortb" => "EORTB.eor_interleave",
            _ => return None,
        },
        SveHistcnt => "HISTCNT.sve",
        SveHistseg => "HISTSEG.sve",
        SveDotMixed => match name {
            "sudot" => "SUDOT.dot_mixed",
            "usdot" => "USDOT.dot_mixed",
            _ => return None,
        },
        SveAbaSame => match name {
            "saba" => "SABA.aba_same",
            "uaba" => "UABA.aba_same",
            _ => return None,
        },
        SveSclamp => "SCLAMP.sve",
        SveUclamp => "UCLAMP.sve",
        SvePmulLong => match name {
            "pmullb" => "PMULLB.pmul_long",
            "pmullt" => "PMULLT.pmul_long",
            _ => return None,
        },
        SveSqdmulLong => match name {
            "sqdmullb" => "SQDMULLB.sqdmul_long",
            "sqdmullt" => "SQDMULLT.sqdmul_long",
            _ => return None,
        },
        SveSqdmulLongIdx => match name {
            "sqdmullb" => "SQDMULLB.sqdmul_long_idx",
            "sqdmullt" => "SQDMULLT.sqdmul_long_idx",
            _ => return None,
        },
        SveSqdmlalLong => match name {
            "sqdmlalb" => "SQDMLALB.sqdmlal_long",
            "sqdmlalt" => "SQDMLALT.sqdmlal_long",
            "sqdmlslb" => "SQDMLSLB.sqdmlal_long",
            "sqdmlslt" => "SQDMLSLT.sqdmlal_long",
            _ => return None,
        },
        SveSqdmlalLongIdx => match name {
            "sqdmlalb" => "SQDMLALB.sqdmlal_long_idx",
            "sqdmlalt" => "SQDMLALT.sqdmlal_long_idx",
            "sqdmlslb" => "SQDMLSLB.sqdmlal_long_idx",
            "sqdmlslt" => "SQDMLSLT.sqdmlal_long_idx",
            _ => return None,
        },
        SveSqdmlalLongBt => match name {
            "sqdmlalbt" => "SQDMLALBT.sqdmlal_long_bt",
            "sqdmlslbt" => "SQDMLSLBT.sqdmlal_long_bt",
            _ => return None,
        },
        SveCmla => "CMLA.sve",
        SveCmlaIdx => "CMLA.idx",
        SveCdot => "CDOT.sve",
        SveCdotIdx => "CDOT.idx",
        SveSqrdcmlah => "SQRDCMLAH.sve",
        SveSqrdcmlahIdx => "SQRDCMLAH.idx",
        SveBsl => "BSL.sve",
        SveBsl1n => "BSL1N.sve",
        SveBsl2n => "BSL2N.sve",
        SveNbsl => "NBSL.sve",
        SveXar => "XAR.sve",
        SveHalvingZpzz => match name {
            "shadd" => "SHADD.halving_zpzz",
            "shsub" => "SHSUB.halving_zpzz",
            "shsubr" => "SHSUBR.halving_zpzz",
            "srhadd" => "SRHADD.halving_zpzz",
            "uhadd" => "UHADD.halving_zpzz",
            "uhsub" => "UHSUB.halving_zpzz",
            "uhsubr" => "UHSUBR.halving_zpzz",
            "urhadd" => "URHADD.halving_zpzz",
            _ => return None,
        },
        SveSatRoundZpzz => match name {
            "sqadd" => "SQADD.sat_round_zpzz",
            "sqrshl" => "SQRSHL.sat_round_zpzz",
            "sqrshlr" => "SQRSHLR.sat_round_zpzz",
            "sqshl" => "SQSHL.sat_round_zpzz",
            "sqshlr" => "SQSHLR.sat_round_zpzz",
            "sqsub" => "SQSUB.sat_round_zpzz",
            "sqsubr" => "SQSUBR.sat_round_zpzz",
            "srshl" => "SRSHL.sat_round_zpzz",
            "srshlr" => "SRSHLR.sat_round_zpzz",
            "suqadd" => "SUQADD.sat_round_zpzz",
            "uqadd" => "UQADD.sat_round_zpzz",
            "uqrshl" => "UQRSHL.sat_round_zpzz",
            "uqrshlr" => "UQRSHLR.sat_round_zpzz",
            "uqshl" => "UQSHL.sat_round_zpzz",
            "uqshlr" => "UQSHLR.sat_round_zpzz",
            "uqsub" => "UQSUB.sat_round_zpzz",
            "uqsubr" => "UQSUBR.sat_round_zpzz",
            "urshl" => "URSHL.sat_round_zpzz",
            "urshlr" => "URSHLR.sat_round_zpzz",
            "usqadd" => "USQADD.sat_round_zpzz",
            _ => return None,
        },
        SveSatUnaryZpz => match name {
            "sqabs" => "SQABS.sat_unary_zpz",
            "sqneg" => "SQNEG.sat_unary_zpz",
            _ => return None,
        },
        SvePairZpzz => match name {
            "addp" => "ADDP.pair_zpzz",
            "smaxp" => "SMAXP.pair_zpzz",
            "sminp" => "SMINP.pair_zpzz",
            "umaxp" => "UMAXP.pair_zpzz",
            "uminp" => "UMINP.pair_zpzz",
            _ => return None,
        },
        SveZipUzpTrnZzz => match name {
            "trn1" => "TRN1.zip_uzp_trn_zzz",
            "trn2" => "TRN2.zip_uzp_trn_zzz",
            "uzp1" => "UZP1.zip_uzp_trn_zzz",
            "uzp2" => "UZP2.zip_uzp_trn_zzz",
            "zip1" => "ZIP1.zip_uzp_trn_zzz",
            "zip2" => "ZIP2.zip_uzp_trn_zzz",
            _ => return None,
        },
        SveZipUzpTrnQ => match name {
            "trn1" => "TRN1.zip_uzp_trn_q",
            "trn2" => "TRN2.zip_uzp_trn_q",
            "uzp1" => "UZP1.zip_uzp_trn_q",
            "uzp2" => "UZP2.zip_uzp_trn_q",
            "zip1" => "ZIP1.zip_uzp_trn_q",
            "zip2" => "ZIP2.zip_uzp_trn_q",
            _ => return None,
        },
        SveRevZz => "REV.zz",
        SveRevbhw => match name {
            "revb" => governed(zeroing, "REVB.revbhw", "REVB.revbhw.z"),
            "revh" => governed(zeroing, "REVH.revbhw", "REVH.revbhw.z"),
            "revw" => governed(zeroing, "REVW.revbhw", "REVW.revbhw.z"),
            _ => return None,
        },
        SveUnpk => match name {
            "sunpkhi" => "SUNPKHI.unpk",
            "sunpklo" => "SUNPKLO.unpk",
            "uunpkhi" => "UUNPKHI.unpk",
            "uunpklo" => "UUNPKLO.unpk",
            _ => return None,
        },
        SveCompact if insn.word() & (1 << 23) == 0 => "COMPACT.bh",
        SveCompact => "COMPACT.sve",
        SveSpliceDes => "SPLICE.des",
        SveSpliceCon => "SPLICE.con",
        SveExtDes => "EXT.des",
        SveExtCon => "EXT.con",
        SveTbl => "TBL.sve",
        SveTbl2 => "TBL.tbl2",
        SveTbx => "TBX.sve",
        SveZipqUzpq => match name {
            "uzpq1" => "UZPQ1.zipq_uzpq",
            "uzpq2" => "UZPQ2.zipq_uzpq",
            "zipq1" => "ZIPQ1.zipq_uzpq",
            "zipq2" => "ZIPQ2.zipq_uzpq",
            _ => return None,
        },
        SveTblq => "TBLQ.sve",
        SveTbxq => "TBXQ.sve",
        SveExpand => "EXPAND.sve",
        SveDupq => "DUPQ.sve",
        SveExtq => "EXTQ.sve",
        SveClastZ => match name {
            "clasta" => "CLASTA.clast_z",
            "clastb" => "CLASTB.clast_z",
            _ => return None,
        },
        SveFabsZpz => governed(zeroing, "FABS.zpz", "FABS.zpz.z"),
        SveFnegZpz => governed(zeroing, "FNEG.zpz", "FNEG.zpz.z"),
        SveFcpy => "FMOV.fcpy",
        SveFdup => "FMOV.fdup",
        SveRevdZpzZero => "REVD.zpz_zero",
        SveSabal => "SABAL.sve",
        SveUabal => "UABAL.sve",
        SveSdotHb => "SDOT.hb",
        SveUdotHb => "UDOT.hb",
        SveSqabsZ => "SQABS.z",
        SveSqnegZ => "SQNEG.z",
        SveMadpt => "MADPT.sve",
        SveMlapt => "MLAPT.sve",
        _ => return None,
    })
}
/// The /M or /Z route of a form with both governing qualifiers.
#[cfg(feature = "arm64")]
fn governed(zeroing: bool, merging: &'static str, zeroed: &'static str) -> &'static str {
    if zeroing {
        zeroed
    } else {
        merging
    }
}
/// Resolve the exact Code/qualifier program of a decoder-native instruction.
#[cfg(feature = "arm64")]
pub fn program_for(insn: &Instruction) -> Option<&'static SemProgram> {
    generated::program_for(route(insn)?)
}

/// Farm64 reports S/D arrangements for both COMPACT encoding classes.
#[cfg(feature = "arm64")]
pub(crate) fn compact_element_bits(insn: &Instruction) -> Option<u16> {
    (insn.code() == Code::SveCompact).then(|| 8 << ((insn.word() >> 22) & 3))
}
/// Frozen decoder views retain bytes, so Code selection survives validation.
#[cfg(feature = "arm64")]
pub fn program_for_view(insn: &dyn InsnView) -> Option<&'static SemProgram> {
    let bytes = insn.encoding()?;
    if bytes.as_bytes().len() != 4 {
        return None;
    }
    let mut decoder = farm64::Decoder::new(
        bytes.as_bytes(),
        insn.address(),
        farm64::DecoderOptions::NONE,
    );
    program_for(&decoder.decode())
}

/// Row prototypes for spellings that have no scalar/NEON definition. Concrete
/// decoding still selects the Code-specific program above.
pub fn prototype_for(mnemonic: &str) -> Option<&'static SemProgram> {
    generated::program_for(match mnemonic {
        "SSHLLB" => "SSHLLB.shift_long_imm",
        "SSHLLT" => "SSHLLT.shift_long_imm",
        "USHLLB" => "USHLLB.shift_long_imm",
        "USHLLT" => "USHLLT.shift_long_imm",
        "PMULLB" => "PMULLB.pmul_long",
        "PMULLT" => "PMULLT.pmul_long",
        "EORBT" => "EORBT.eor_interleave",
        "EORTB" => "EORTB.eor_interleave",
        "BSL1N" => "BSL1N.sve",
        "BSL2N" => "BSL2N.sve",
        "NBSL" => "NBSL.sve",
        "ADCLB" => "ADCLB.add_carry_long",
        "ADCLT" => "ADCLT.add_carry_long",
        "SBCLB" => "SBCLB.add_carry_long",
        "SBCLT" => "SBCLT.add_carry_long",
        "CDOT" => "CDOT.sve",
        "BEXT" => "BEXT.bit_perm",
        "BDEP" => "BDEP.bit_perm",
        "BGRP" => "BGRP.bit_perm",
        "SQDMULLB" => "SQDMULLB.sqdmul_long",
        "SQDMULLT" => "SQDMULLT.sqdmul_long",
        "SQDMLALB" => "SQDMLALB.sqdmlal_long",
        "SQDMLALT" => "SQDMLALT.sqdmlal_long",
        "SQDMLSLB" => "SQDMLSLB.sqdmlal_long",
        "SQDMLSLT" => "SQDMLSLT.sqdmlal_long",
        "SQDMLALBT" => "SQDMLALBT.sqdmlal_long_bt",
        "SQDMLSLBT" => "SQDMLSLBT.sqdmlal_long_bt",
        "CADD" => "CADD.sve",
        "SQCADD" => "SQCADD.sve",
        "CMLA" => "CMLA.sve",
        "SQRDCMLAH" => "SQRDCMLAH.sve",
        "HISTCNT" => "HISTCNT.sve",
        "HISTSEG" => "HISTSEG.sve",
        "SADDLB" => "SADDLB.add_long",
        "SADDLT" => "SADDLT.add_long",
        "UADDLB" => "UADDLB.add_long",
        "UADDLT" => "UADDLT.add_long",
        "SSUBLB" => "SSUBLB.add_long",
        "SSUBLT" => "SSUBLT.add_long",
        "USUBLB" => "USUBLB.add_long",
        "USUBLT" => "USUBLT.add_long",
        "SADDLBT" => "SADDLBT.add_long_bt",
        "SSUBLBT" => "SSUBLBT.add_long_bt",
        "SSUBLTB" => "SSUBLTB.add_long_bt",
        "SADDWB" => "SADDWB.add_wide",
        "SADDWT" => "SADDWT.add_wide",
        "UADDWB" => "UADDWB.add_wide",
        "UADDWT" => "UADDWT.add_wide",
        "SSUBWB" => "SSUBWB.add_wide",
        "SSUBWT" => "SSUBWT.add_wide",
        "USUBWB" => "USUBWB.add_wide",
        "USUBWT" => "USUBWT.add_wide",
        "SMULLB" => "SMULLB.mul_long",
        "SMULLT" => "SMULLT.mul_long",
        "UMULLB" => "UMULLB.mul_long",
        "UMULLT" => "UMULLT.mul_long",
        "SMLALB" => "SMLALB.mla_long",
        "SMLALT" => "SMLALT.mla_long",
        "UMLALB" => "UMLALB.mla_long",
        "UMLALT" => "UMLALT.mla_long",
        "SMLSLB" => "SMLSLB.mla_long",
        "SMLSLT" => "SMLSLT.mla_long",
        "UMLSLB" => "UMLSLB.mla_long",
        "UMLSLT" => "UMLSLT.mla_long",
        "SABDLB" => "SABDLB.abd_long",
        "SABDLT" => "SABDLT.abd_long",
        "UABDLB" => "UABDLB.abd_long",
        "UABDLT" => "UABDLT.abd_long",
        "SABALB" => "SABALB.aba_long",
        "SABALT" => "SABALT.aba_long",
        "UABALB" => "UABALB.aba_long",
        "UABALT" => "UABALT.aba_long",
        "SUBR" => "SUBR.zpzz",
        "SDIVR" => "SDIVR.zpzz",
        "UDIVR" => "UDIVR.zpzz",
        "CNOT" => "CNOT.zpz",
        "NOT" => "NOT.zpz",
        "UXTW" => "UXTW.zpz",
        "ASRD" => "ASRD.prototype",
        "ASRR" => "ASRR.zpzz",
        "LSRR" => "LSRR.zpzz",
        "LSLR" => "LSLR.zpzz",
        "DUPM" => "DUPM.zi",
        "MOVPRFX" => "MOVPRFX.zpz",
        "CPY" => "MOV.cpy_imm_merge",
        "INSR" => "INSR.scalar",
        "INDEX" => "INDEX.imm_imm",
        "SUNPKHI" => "SUNPKHI.unpk",
        "SUNPKLO" => "SUNPKLO.unpk",
        "UUNPKHI" => "UUNPKHI.unpk",
        "UUNPKLO" => "UUNPKLO.unpk",
        "TBXQ" => "TBXQ.sve",
        "COMPACT" => "COMPACT.sve",
        "ADDPT" => "ADDPT.pred",
        "SUBPT" => "SUBPT.pred",
        "MADPT" => "MADPT.prototype",
        "MLAPT" => "MLAPT.prototype",
        "EXPAND" => "EXPAND.sve",
        "TBLQ" => "TBLQ.sve",
        "DUPQ" => "DUPQ.sve",
        "EXTQ" => "EXTQ.sve",
        "ZIPQ1" => "ZIPQ1.zipq_uzpq",
        "ZIPQ2" => "ZIPQ2.zipq_uzpq",
        "UZPQ1" => "UZPQ1.zipq_uzpq",
        "UZPQ2" => "UZPQ2.zipq_uzpq",
        "SPLICE" => "SPLICE.des",
        "CLASTA" => "CLASTA.clast_z",
        "CLASTB" => "CLASTB.clast_z",
        "SHSUBR" => "SHSUBR.halving_zpzz",
        "UHSUBR" => "UHSUBR.halving_zpzz",
        "SQSUBR" => "SQSUBR.sat_round_zpzz",
        "UQSUBR" => "UQSUBR.sat_round_zpzz",
        "SRSHLR" => "SRSHLR.sat_round_zpzz",
        "URSHLR" => "URSHLR.sat_round_zpzz",
        "SQSHLR" => "SQSHLR.sat_round_zpzz",
        "UQSHLR" => "UQSHLR.sat_round_zpzz",
        "SQRSHLR" => "SQRSHLR.sat_round_zpzz",
        "UQRSHLR" => "UQRSHLR.sat_round_zpzz",
        "MAD" => "MAD.zpzzz",
        "MSB" => "MSB.zpzzz",
        _ => return None,
    })
}
