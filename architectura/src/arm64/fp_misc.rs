//! FAMAX/FAMIN route selection for `semantics/arm64/fp_absolute_minmax.asem`.

/// FAMAX/FAMIN select the generated `semantics/arm64/fp_absolute_minmax.asem`
/// route for the destination arrangement.
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static architectura_core::SemProgram> {
    let farm64::Operand::Reg { arr: Some(arr), .. } = insn.op(0) else {
        return None;
    };
    let route = match (insn.code(), arr.element_bits(), arr.element_count()) {
        (farm64::Code::FamaxVec, 16, 4) => "FAMAX.4h",
        (farm64::Code::FamaxVec, 16, 8) => "FAMAX.8h",
        (farm64::Code::FamaxVec, 32, 2) => "FAMAX.2s",
        (farm64::Code::FamaxVec, 32, 4) => "FAMAX.4s",
        (farm64::Code::FamaxVec, 64, 2) => "FAMAX.2d",
        (farm64::Code::FaminVec, 16, 4) => "FAMIN.4h",
        (farm64::Code::FaminVec, 16, 8) => "FAMIN.8h",
        (farm64::Code::FaminVec, 32, 2) => "FAMIN.2s",
        (farm64::Code::FaminVec, 32, 4) => "FAMIN.4s",
        (farm64::Code::FaminVec, 64, 2) => "FAMIN.2d",
        _ => return None,
    };
    let p = crate::arm64::programs::fp_absolute_minmax::program_for(route)?;
    let v = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    Some(
        crate::arm64::programs::neon_vector_state::vector_overlap(p, &v, insn.mnemonic().name())
            .unwrap_or(p),
    )
}
