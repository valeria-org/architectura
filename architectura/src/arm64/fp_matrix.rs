//! Dense FP16/FP32/FP64 matrix multiply-add (FMMLA, SVE BFMMLA) and FP16 FDOT:
//! decoded-form selection for the generated `semantics/arm64/bf_fp_matrix.asem`
//! programs.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    bits: u16,
    source: u16,
    mode: u8,
    width: u16,
    dot: bool,
    bfloat: bool,
    indexed: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand, RegClass};
    if !matches!(
        insn.code(),
        Code::SveFmmla
            | Code::SveFmmlaF16
            | Code::SveFmmlaF16F32
            | Code::SveBfmmlaH
            | Code::FmmlaVecF16
            | Code::FmmlaVecF16F32
            | Code::NeonFdotF16Vec
            | Code::NeonFdotF16Idx
    ) {
        return None;
    }
    let Operand::Reg {
        reg, arr: Some(a), ..
    } = insn.op(0)
    else {
        return None;
    };
    let Operand::Reg { arr: Some(b), .. } = insn.op(1) else {
        return None;
    };
    Some(Form {
        bfloat: insn.code() == Code::SveBfmmlaH,
        dot: matches!(insn.code(), Code::NeonFdotF16Vec | Code::NeonFdotF16Idx),
        indexed: insn.code() == Code::NeonFdotF16Idx,
        bits: a.element_bits(),
        source: b.element_bits(),
        mode: u8::from(reg.class() == RegClass::Sve),
        width: if a.is_scalable() {
            2048
        } else {
            a.element_bits() * u16::from(a.element_count())
        },
    })
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    form(insn).is_some()
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let p = program(f)?;
    if f.mode == 0 {
        let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
        Some(
            crate::arm64::programs::neon_vector_state::vector_overlap(p, &view, "FMMLA")
                .unwrap_or(p),
        )
    } else {
        Some(p)
    }
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    if name != "FMMLA" {
        return None;
    }
    program(PROTOTYPE)
}
const PROTOTYPE: Form = Form {
    bits: 32,
    source: 32,
    mode: 1,
    width: 2048,
    dot: false,
    bfloat: false,
    indexed: false,
};
/// The generated `semantics/arm64/bf_fp_matrix.asem` route for a form, e.g.
/// `FMMLA.sve.s.h` (FP16 into FP32) or `FDOT.4s.idx` (the element index is
/// read from operand 2's decoded lane).
fn program(f: Form) -> Option<&'static SemProgram> {
    let route = crate::arm64::bfloat::Route::new();
    let route = if f.dot {
        route
            .push(if f.width == 64 { "FDOT.2s" } else { "FDOT.4s" })
            .push(if f.indexed { ".idx" } else { "" })
    } else if f.bfloat {
        route.push("BFMMLA.sve.h")
    } else {
        route
            .push(if f.mode == 0 { "FMMLA." } else { "FMMLA.sve." })
            .push(match (f.bits, f.source) {
                (16, _) if f.mode == 0 => "8h",
                (16, _) => "h",
                (32, 16) if f.mode == 0 => "4s.h",
                (32, 16) => "s.h",
                (32, _) => "s",
                _ => "d",
            })
    };
    route.lookup(crate::arm64::programs::bf_fp_matrix::program_for)
}
