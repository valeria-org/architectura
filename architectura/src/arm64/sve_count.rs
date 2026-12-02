//! SVE element/predicate counts and increment/decrement route selection;
//! the semantics are authored in `semantics/arm64/sve_pred_count.asem`.
use architectura_core::SemProgram;

/// Operation rows: INC, DEC, SQINC, SQDEC, UQINC, UQDEC; columns: element
/// size B/H/W/D (8/16/32/64 bits). `.sx` only exists for SQINC/SQDEC and
/// `.vec` only for H/W/D; the other entries are never selected.
const OPS: [&str; 6] = ["inc", "dec", "sqinc", "sqdec", "uqinc", "uqdec"];
const SCALAR: [[&str; 4]; 6] = [
    ["INCB", "INCH", "INCW", "INCD"],
    ["DECB", "DECH", "DECW", "DECD"],
    ["SQINCB", "SQINCH", "SQINCW", "SQINCD"],
    ["SQDECB", "SQDECH", "SQDECW", "SQDECD"],
    ["UQINCB", "UQINCH", "UQINCW", "UQINCD"],
    ["UQDECB", "UQDECH", "UQDECW", "UQDECD"],
];
#[cfg(feature = "arm64")]
const SCALAR_SX: [[&str; 4]; 6] = [
    ["INCB.sx", "INCH.sx", "INCW.sx", "INCD.sx"],
    ["DECB.sx", "DECH.sx", "DECW.sx", "DECD.sx"],
    ["SQINCB.sx", "SQINCH.sx", "SQINCW.sx", "SQINCD.sx"],
    ["SQDECB.sx", "SQDECH.sx", "SQDECW.sx", "SQDECD.sx"],
    ["UQINCB.sx", "UQINCH.sx", "UQINCW.sx", "UQINCD.sx"],
    ["UQDECB.sx", "UQDECH.sx", "UQDECW.sx", "UQDECD.sx"],
];
#[cfg(feature = "arm64")]
const VECTOR: [[&str; 4]; 6] = [
    ["INCB.vec", "INCH.vec", "INCW.vec", "INCD.vec"],
    ["DECB.vec", "DECH.vec", "DECW.vec", "DECD.vec"],
    ["SQINCB.vec", "SQINCH.vec", "SQINCW.vec", "SQINCD.vec"],
    ["SQDECB.vec", "SQDECH.vec", "SQDECW.vec", "SQDECD.vec"],
    ["UQINCB.vec", "UQINCH.vec", "UQINCW.vec", "UQINCD.vec"],
    ["UQDECB.vec", "UQDECH.vec", "UQDECW.vec", "UQDECD.vec"],
];
const PRED_SCALAR: [[&str; 4]; 6] = [
    ["INCP.b", "INCP.h", "INCP.s", "INCP.d"],
    ["DECP.b", "DECP.h", "DECP.s", "DECP.d"],
    ["SQINCP.b", "SQINCP.h", "SQINCP.s", "SQINCP.d"],
    ["SQDECP.b", "SQDECP.h", "SQDECP.s", "SQDECP.d"],
    ["UQINCP.b", "UQINCP.h", "UQINCP.s", "UQINCP.d"],
    ["UQDECP.b", "UQDECP.h", "UQDECP.s", "UQDECP.d"],
];
#[cfg(feature = "arm64")]
const PRED_SCALAR_SX: [[&str; 4]; 6] = [
    ["INCP.sx.b", "INCP.sx.h", "INCP.sx.s", "INCP.sx.d"],
    ["DECP.sx.b", "DECP.sx.h", "DECP.sx.s", "DECP.sx.d"],
    ["SQINCP.sx.b", "SQINCP.sx.h", "SQINCP.sx.s", "SQINCP.sx.d"],
    ["SQDECP.sx.b", "SQDECP.sx.h", "SQDECP.sx.s", "SQDECP.sx.d"],
    ["UQINCP.sx.b", "UQINCP.sx.h", "UQINCP.sx.s", "UQINCP.sx.d"],
    ["UQDECP.sx.b", "UQDECP.sx.h", "UQDECP.sx.s", "UQDECP.sx.d"],
];
#[cfg(feature = "arm64")]
const PRED_VECTOR: [[&str; 4]; 6] = [
    ["INCP.vec.b", "INCP.vec.h", "INCP.vec.s", "INCP.vec.d"],
    ["DECP.vec.b", "DECP.vec.h", "DECP.vec.s", "DECP.vec.d"],
    [
        "SQINCP.vec.b",
        "SQINCP.vec.h",
        "SQINCP.vec.s",
        "SQINCP.vec.d",
    ],
    [
        "SQDECP.vec.b",
        "SQDECP.vec.h",
        "SQDECP.vec.s",
        "SQDECP.vec.d",
    ],
    [
        "UQINCP.vec.b",
        "UQINCP.vec.h",
        "UQINCP.vec.s",
        "UQINCP.vec.d",
    ],
    [
        "UQDECP.vec.b",
        "UQDECP.vec.h",
        "UQDECP.vec.s",
        "UQDECP.vec.d",
    ],
];
const COUNT: [&str; 4] = ["CNTB", "CNTH", "CNTW", "CNTD"];
const COUNT_PREDICATE: [&str; 4] = ["CNTP.b", "CNTP.h", "CNTP.s", "CNTP.d"];

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::{Code, Operand};
    let size = ((insn.word() >> 22) & 3) as usize;
    let name = insn.mnemonic().name();
    let predicated = matches!(
        insn.code(),
        Code::SveCntp
            | Code::SveIncDecPScalar
            | Code::SveIncDecPVector
            | Code::SveSqIncDecPScalarSx
    );
    let op = || {
        let stem = if predicated {
            name.strip_suffix('p')?
        } else {
            &name[..name.len().checked_sub(1)?]
        };
        OPS.iter().position(|op| *op == stem)
    };
    // A 32-bit source with a 64-bit destination sign-extends the result.
    let sx = matches!(insn.op(if predicated { 2 } else { 1 }), Operand::Reg { reg, .. } if reg.width_bits() == 32)
        && matches!(insn.op(0), Operand::Reg { reg, .. } if reg.width_bits() == 64);
    Some(match insn.code() {
        Code::SveCntElem => COUNT[size],
        Code::SveCntp => COUNT_PREDICATE[size],
        Code::SveIncDecScalar | Code::SveSqIncDecScalarSx if sx => SCALAR_SX[op()?][size],
        Code::SveIncDecScalar | Code::SveSqIncDecScalarSx => SCALAR[op()?][size],
        Code::SveIncDecVector => VECTOR[op()?][size],
        Code::SveIncDecPScalar | Code::SveSqIncDecPScalarSx if sx => PRED_SCALAR_SX[op()?][size],
        Code::SveIncDecPScalar | Code::SveSqIncDecPScalarSx => PRED_SCALAR[op()?][size],
        Code::SveIncDecPVector => PRED_VECTOR[op()?][size],
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    use farm64::Code;
    matches!(insn.code(), Code::SveIncDecVector | Code::SveIncDecPVector)
        .then(|| 8 << ((insn.word() >> 22) & 3))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_count::program_for(route(insn)?)
}
/// Mnemonic prototypes use the default `ALL, MUL #1` scalar form.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let lower = name.to_ascii_lowercase();
    let size = match lower.as_bytes().last()? {
        b'h' => 1,
        b'w' => 2,
        b'd' => 3,
        _ => 0,
    };
    let route = if lower == "cntp" {
        COUNT_PREDICATE[0]
    } else if let Some(stem) = lower.strip_suffix('p') {
        PRED_SCALAR[OPS.iter().position(|op| *op == stem)?][0]
    } else if let Some(row) = lower.strip_prefix("cnt") {
        COUNT[["b", "h", "w", "d"].iter().position(|t| *t == row)?]
    } else {
        SCALAR[OPS.iter().position(|op| *op == &lower[..lower.len() - 1])?][size]
    };
    crate::arm64::programs::sve_pred_count::program_for(route)
}
