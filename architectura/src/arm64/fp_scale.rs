//! FSCALE/BFSCALE route selection for the generated
//! `semantics/arm64/fp_scale_pow2.asem` programs (Advanced SIMD, SVE2, SME2).
use architectura_core::SemProgram;

/// Route parts: mnemonic, form (`<T>` arrangement for Advanced SIMD, `z` for
/// SVE, `x2`/`x4` for SME2 with a single scale vector, `x2m`/`x4m` with a
/// multi-vector scale) and element suffix (`h`/`s`/`d`; none for fixed).
#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<[&'static str; 3]> {
    use farm64::{Code, Operand};
    let (mnemonic, form) = match insn.code() {
        Code::FscaleVec => ("FSCALE", ""),
        Code::SveFscaleZpzz => ("FSCALE", "z"),
        Code::SveBfscale => ("BFSCALE", "z"),
        Code::SmeFscaleMVS2 => ("FSCALE", "x2"),
        Code::SmeFscaleMVS4 => ("FSCALE", "x4"),
        Code::SmeFscaleMVMV2 => ("FSCALE", "x2m"),
        Code::SmeFscaleMVMV4 => ("FSCALE", "x4m"),
        Code::SmeBfscaleMVS2 => ("BFSCALE", "x2"),
        Code::SmeBfscaleMVS4 => ("BFSCALE", "x4"),
        Code::SmeBfscaleMV2 => ("BFSCALE", "x2m"),
        Code::SmeBfscaleMV4 => ("BFSCALE", "x4m"),
        _ => return None,
    };
    let (bits, count) = match insn.op(0) {
        Operand::SveVecGroup { arr: Some(a), .. } => (a.element_bits(), 0),
        Operand::Reg { arr: Some(a), .. } if a.is_scalable() => (a.element_bits(), 0),
        Operand::Reg { arr: Some(a), .. } => (a.element_bits(), a.element_count()),
        _ => return None,
    };
    let element = match (form, bits, count) {
        ("", 16, 4) => "4h",
        ("", 16, 8) => "8h",
        ("", 32, 2) => "2s",
        ("", 32, 4) => "4s",
        ("", 64, 2) => "2d",
        (_, 16, 0) if !form.is_empty() => "h",
        (_, 32, 0) if !form.is_empty() => "s",
        (_, 64, 0) if !form.is_empty() => "d",
        _ => return None,
    };
    Some([mnemonic, form, element])
}
#[cfg(feature = "arm64")]
fn generated(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let [mnemonic, form, element] = route(insn)?;
    let parts: &[&str] = if form.is_empty() {
        &[mnemonic, element]
    } else {
        &[mnemonic, form, element]
    };
    crate::arm64::fp8_arith::joined_route(crate::arm64::programs::fp_scale_pow2::program_for, parts)
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    generated(insn).is_some()
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    generated(insn)?;
    match insn.op(0) {
        farm64::Operand::SveVecGroup { arr: Some(a), .. }
        | farm64::Operand::Reg { arr: Some(a), .. } => Some(a.element_bits()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let p = generated(insn)?;
    if insn.code() != farm64::Code::FscaleVec {
        return Some(p);
    }
    let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    Some(crate::arm64::programs::neon_vector_state::vector_overlap(p, &view, "FSCALE").unwrap_or(p))
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::fp_scale_pow2::program_for(match name {
        "FSCALE" => "FSCALE.z.s",
        "BFSCALE" => "BFSCALE.z.h",
        _ => return None,
    })
}
