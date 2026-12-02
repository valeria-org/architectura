//! Fixed-width and scalable complex FP add and fused multiply-accumulate
//! (FCADD/FCMLA): decoded-form selection for the generated
//! `semantics/arm64/bf_fp_complex.asem` programs.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    scalable: bool,
    accumulate: bool,
    indexed: bool,
    bits: u16,
    width: u16,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand};
    let (scalable, accumulate, predicated) = match insn.code() {
        Code::FcaddVec => (false, false, false),
        Code::FcmlaVec => (false, true, false),
        Code::SveFcadd => (true, false, true),
        Code::SveFcmlaZpzzz => (true, true, true),
        Code::SveFcmlaIdx => (true, true, false),
        _ => return None,
    };
    let Operand::Reg { arr: Some(arr), .. } = insn.op(0) else {
        return None;
    };
    let indexed = matches!(
        insn.op(if predicated { 3 } else { 2 }),
        Operand::Reg { lane: Some(_), .. }
    );
    Some(Form {
        scalable,
        accumulate,
        indexed,
        bits: arr.element_bits(),
        width: if scalable {
            2048
        } else {
            64 << ((insn.word() >> 30) & 1)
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
    let program = program(f)?;
    if f.scalable {
        Some(program)
    } else {
        let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
        Some(
            crate::arm64::programs::neon_vector_state::vector_overlap(
                program,
                &view,
                if f.accumulate { "FCMLA" } else { "FCADD" },
            )
            .unwrap_or(program),
        )
    }
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    if !matches!(name, "FCADD" | "FCMLA") {
        return None;
    }
    program(Form {
        scalable: false,
        accumulate: name == "FCMLA",
        indexed: false,
        bits: 32,
        width: 128,
    })
}
/// The generated `semantics/arm64/bf_fp_complex.asem` route for a form, e.g.
/// `FCMLA.8h.idx` or `FCADD.sve.d`.
fn program(f: Form) -> Option<&'static SemProgram> {
    let shape = if f.scalable {
        match f.bits {
            16 => "sve.h",
            32 => "sve.s",
            _ => "sve.d",
        }
    } else {
        match (f.bits, f.width) {
            (16, 64) => "4h",
            (16, _) => "8h",
            (32, 64) => "2s",
            (32, _) => "4s",
            _ => "2d",
        }
    };
    crate::arm64::bfloat::Route::new()
        .push(if f.accumulate { "FCMLA." } else { "FCADD." })
        .push(shape)
        .push(if f.indexed { ".idx" } else { "" })
        .lookup(crate::arm64::programs::bf_fp_complex::program_for)
}
