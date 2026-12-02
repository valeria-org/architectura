//! FP8 dot products and widening multiply-add: route selection for the
//! generated `semantics/arm64/fp8_dot_mla.asem` programs.
use architectura_core::SemProgram;
/// Join route parts with `.` on the stack and resolve them through `lookup`.
#[cfg(feature = "arm64")]
pub(crate) fn joined_route(
    lookup: fn(&str) -> Option<&'static SemProgram>,
    parts: &[&str],
) -> Option<&'static SemProgram> {
    let mut buffer = [0u8; 48];
    let mut length = 0;
    for (n, part) in parts.iter().enumerate() {
        if n != 0 {
            *buffer.get_mut(length)? = b'.';
            length += 1;
        }
        buffer
            .get_mut(length..length + part.len())?
            .copy_from_slice(part.as_bytes());
        length += part.len();
    }
    lookup(core::str::from_utf8(&buffer[..length]).ok()?)
}
/// Generated `semantics/arm64/fp8_dot_mla.asem` route parts for an FP8
/// multiply-add, dot or matrix form: mnemonic, shape (`<T>` arrangement for
/// Advanced SIMD, `z`/`zh`/`zs` for SVE) and whether the form is indexed.
#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<(&'static str, &'static str, bool)> {
    use farm64::{Code, Operand};
    let (mnemonic, sve) = match insn.code() {
        Code::FdotVec | Code::FdotIdx => ("FDOT", false),
        Code::FmlalbVec => ("FMLALB", false),
        Code::FmlaltVec => ("FMLALT", false),
        Code::FmlallbbVec => ("FMLALLBB", false),
        Code::FmlallbtVec => ("FMLALLBT", false),
        Code::FmlalltbVec => ("FMLALLTB", false),
        Code::FmlallttVec => ("FMLALLTT", false),
        Code::FmmlaVecF8F16 | Code::FmmlaVecF8F32 => ("FMMLA", false),
        Code::SveFmlalbFp8 | Code::SveFmlalbFp8Idx => ("FMLALB", true),
        Code::SveFmlaltFp8 | Code::SveFmlaltFp8Idx => ("FMLALT", true),
        Code::SveFmlallbbFp8 | Code::SveFmlallbbFp8Idx => ("FMLALLBB", true),
        Code::SveFmlallbtFp8 | Code::SveFmlallbtFp8Idx => ("FMLALLBT", true),
        Code::SveFmlalltbFp8 | Code::SveFmlalltbFp8Idx => ("FMLALLTB", true),
        Code::SveFmlallttFp8 | Code::SveFmlallttFp8Idx => ("FMLALLTT", true),
        Code::SveFdotShVec
        | Code::SveFdotShIdx
        | Code::SveFdotHbVec
        | Code::SveFdotHbIdx
        | Code::SveFdotSbVec
        | Code::SveFdotSbIdx => ("FDOT", true),
        Code::SveFmmlaF8F32 | Code::SveFmmlaF8 => ("FMMLA", true),
        _ => return None,
    };
    let Operand::Reg { arr: Some(a), .. } = insn.op(0) else {
        return None;
    };
    let shape = match (sve, mnemonic, a.element_bits(), a.element_count()) {
        (true, "FMLALB" | "FMLALT" | "FMLALLBB" | "FMLALLBT" | "FMLALLTB" | "FMLALLTT", _, _) => {
            "z"
        }
        (true, _, 16, _) => "zh",
        (true, _, 32, _) => "zs",
        (false, _, 16, 4) => "4h",
        (false, _, 16, 8) => "8h",
        (false, _, 32, 2) => "2s",
        (false, _, 32, 4) => "4s",
        _ => return None,
    };
    let indexed = matches!(insn.op(2), Operand::Reg { lane: Some(_), .. });
    Some((mnemonic, shape, indexed))
}
#[cfg(feature = "arm64")]
fn generated(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let (mnemonic, shape, indexed) = route(insn)?;
    let parts: &[&str] = if indexed {
        &[mnemonic, shape, "idx"]
    } else {
        &[mnemonic, shape]
    };
    joined_route(crate::arm64::programs::fp8_dot_mla::program_for, parts)
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    generated(insn).is_some()
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    generated(insn)?;
    match insn.op(0) {
        farm64::Operand::Reg { arr: Some(a), .. } => Some(a.element_bits()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let p = generated(insn)?;
    if route(insn)?.1.starts_with('z') {
        return Some(p);
    }
    let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    let name = crate::arm64::ARM64_SEMANTICS
        [usize::from(crate::arm64::decode::sem_index_for_mnemonic(insn.mnemonic())?.get())]
    .mnemonic;
    Some(crate::arm64::programs::neon_vector_state::vector_overlap(p, &view, name).unwrap_or(p))
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let route = match name {
        "FMLALB" => "FMLALB.z",
        "FMLALT" => "FMLALT.z",
        "FMLALLBB" => "FMLALLBB.z",
        "FMLALLBT" => "FMLALLBT.z",
        "FMLALLTB" => "FMLALLTB.z",
        "FMLALLTT" => "FMLALLTT.z",
        "FMMLA" => "FMMLA.zs",
        _ => return None,
    };
    crate::arm64::programs::fp8_dot_mla::program_for(route)
}
