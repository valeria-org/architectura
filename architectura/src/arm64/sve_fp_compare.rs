//! SVE floating-point comparisons into a predicate.
//! The semantics are authored in `semantics/arm64/sve_fp_compare.asem`; this
//! module only selects the generated route for a decoded form.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SveFacgeZz => "FACGE.zz",
        Code::SveFacgtZz => "FACGT.zz",
        Code::SveFcmeqZ0 => "FCMEQ.z0",
        Code::SveFcmeqZz => "FCMEQ.zz",
        Code::SveFcmgeZ0 => "FCMGE.z0",
        Code::SveFcmgeZz => "FCMGE.zz",
        Code::SveFcmgtZ0 => "FCMGT.z0",
        Code::SveFcmgtZz => "FCMGT.zz",
        Code::SveFcmleZ0 => "FCMLE.z0",
        Code::SveFcmltZ0 => "FCMLT.z0",
        Code::SveFcmneZ0 => "FCMNE.z0",
        Code::SveFcmneZz => "FCMNE.zz",
        Code::SveFcmuoZz => "FCMUO.zz",
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_compare::program_for(route(insn)?)
}
/// The register-register form stands for each mnemonic.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_compare::program_for(match name {
        "FCMNE" => "FCMNE.zz",
        "FCMUO" => "FCMUO.zz",
        _ => return None,
    })
}
/// Retained for the fp8/fp_complex/SME Rust builders until their ports land.
/// Returns effective AArch64 FPCR: AFP-only AH/FIZ are cleared when unavailable.
/// AHP is ignored by the value graph. The binding must preserve all guest state.
pub const CONTROLS: architectura_core::OpaqueIntrinsicTemplateRef<'static> =
    architectura_core::OpaqueIntrinsicTemplateRef::Borrowed(
        architectura_core::OpaqueIntrinsicSpecRef {
            volatile: true,
            fidelity: architectura_core::SemanticFidelity {
                facets: architectura_core::ObservableFacets::EXTERNAL
                    .union(architectura_core::ObservableFacets::ORDERING),
                ..architectura_core::OpaqueIntrinsicSpecRef::pure("aarch64.sve.fp.compare.controls")
                    .fidelity
            },
            ..architectura_core::OpaqueIntrinsicSpecRef::pure("aarch64.sve.fp.compare.controls")
        },
    );
