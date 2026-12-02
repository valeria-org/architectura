//! SME architectural access and mode transitions.
//!
//! SMSTART/SMSTOP use CheckSMEAccess, which differs from CheckSMEEnabled:
//! system access does not also require SIMD/FP access. Z/P/FFR, FPSR/FPMR,
//! ZA and ZT0 transition effects are explicit neutral register dataflow in
//! the generated `semantics/arm64/sme_mode.asem` programs; this module only
//! selects their route and binds the guest access query.
use architectura_core::SemProgram;

pub const ACCESS_QUERY_ID: &str = "aarch64.sme.system_access";
/// A guest resolves CPACR/CPTR and exception priorities before returning.
/// The query receives the new enable bit and the SM/ZA selector, and returns
/// a one-bit FEAT_SME2 identity. It performs no architectural register writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemAccess {
    pub sme_implemented: bool,
    pub sme2_implemented: bool,
    pub allowed: Option<bool>,
}
impl SystemAccess {
    pub fn resolve(self) -> Result<bool, crate::arm64::sve::ScalableStateError> {
        use crate::arm64::sve::ScalableStateError::*;
        if !self.sme_implemented {
            return Err(FeatureUnavailable);
        }
        match self.allowed {
            None => Err(MissingAccessBinding),
            Some(false) => Err(AccessTrap),
            Some(true) => Ok(self.sme2_implemented),
        }
    }
}
pub fn fidelity(mnemonic: &str) -> architectura_core::SemanticFidelity {
    let claim = architectura_core::SemanticFidelity::coverage_claim(
        architectura_core::CoverageLabel::Partial,
        architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE
            .union(architectura_core::FidelityReasons::MISSING_FAULT_DETAIL),
    );
    if mnemonic == "SMSTOP" {
        claim.with_choice_kinds(architectura_core::ChoiceKinds::UNSPECIFIED)
    } else {
        claim
    }
}
pub fn prototype_for(mnemonic: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_mode::program_for(match mnemonic {
        "SMSTART" => "SMSTART",
        "SMSTOP" => "SMSTOP",
        _ => return None,
    })
}
/// Decoded-form selection: CRm<2:1> names PSTATE.SM (01), PSTATE.ZA (10) or
/// both (11); other MSR SVCR* encodings are not SMSTART/SMSTOP.
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let crm = (insn.word() >> 8) & 15;
    if crm & 8 != 0 {
        return None;
    }
    let route = match (insn.code(), (crm >> 1) & 3) {
        (farm64::Code::Smstart, 1) => "SMSTART.sm",
        (farm64::Code::Smstart, 2) => "SMSTART.za",
        (farm64::Code::Smstart, 3) => "SMSTART",
        (farm64::Code::Smstop, 1) => "SMSTOP.sm",
        (farm64::Code::Smstop, 2) => "SMSTOP.za",
        (farm64::Code::Smstop, 3) => "SMSTOP",
        _ => return None,
    };
    crate::arm64::programs::sme_mode::program_for(route)
}
