//! Scalable IEEE arithmetic, fused multiply-add, min/max, pairwise, square
//! root, FLOGB/FAMAX/FAMIN/FCLAMP and conversions with explicit per-lane
//! ordinary FP status. The semantics are authored in
//! `semantics/arm64/sve_fp_arith.asem`; this module only selects the generated
//! route for a decoded form. The effects binding retains guest Arm controls and
//! enabled-exception policy.
use architectura_core::SemProgram;

/// A decoded form's generated route: one program, one per element size
/// (16/32/64; `""` where the size does not encode), or one per conversion
/// `(from, to)` element-size pair.
#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
pub(crate) enum Route {
    One(&'static str),
    Sized([&'static str; 3]),
    Convert(&'static [(u16, u16, &'static str)]),
}

#[cfg(feature = "arm64")]
impl Route {
    pub(crate) fn select(self, bits: u16, from: u16) -> Option<&'static str> {
        let name = match self {
            Route::One(name) => name,
            Route::Sized(names) => match bits {
                16 => names[0],
                32 => names[1],
                64 => names[2],
                _ => "",
            },
            Route::Convert(pairs) => pairs
                .iter()
                .find(|&&(f, t, _)| (f, t) == (from, bits))
                .map_or("", |&(_, _, name)| name),
        };
        (!name.is_empty()).then_some(name)
    }
}

/// Element size of the destination Z register (operand 0).
#[cfg(feature = "arm64")]
pub(crate) fn destination_bits(insn: &farm64::Instruction) -> Option<u16> {
    match insn.op(0) {
        farm64::Operand::Reg { arr: Some(arr), .. } => Some(arr.element_bits()),
        _ => None,
    }
}

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<Route> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SveFabdZpzz => Route::One("FABD.zpzz"),
        Code::SveFaddZpzi => Route::One("FADD.zpzi"),
        Code::SveFaddZpzz => Route::One("FADD.zpzz"),
        Code::SveFaddZzz => Route::One("FADD.zzz"),
        Code::SveFaddpZpzz => Route::One("FADDP.zpzz"),
        Code::SveFamax => Route::Sized(["FAMAX.h", "FAMAX.s", "FAMAX.d"]),
        Code::SveFamin => Route::Sized(["FAMIN.h", "FAMIN.s", "FAMIN.d"]),
        Code::SveFclamp => Route::One("FCLAMP"),
        Code::SveFcvt => Route::Convert(&[
            (16, 32, "FCVT.16to32"),
            (16, 64, "FCVT.16to64"),
            (32, 16, "FCVT.32to16"),
            (32, 64, "FCVT.32to64"),
            (64, 16, "FCVT.64to16"),
            (64, 32, "FCVT.64to32"),
        ]),
        Code::SveFcvtZ => Route::Convert(&[
            (16, 32, "FCVT.z.16to32"),
            (16, 64, "FCVT.z.16to64"),
            (32, 16, "FCVT.z.32to16"),
            (32, 64, "FCVT.z.32to64"),
            (64, 16, "FCVT.z.64to16"),
            (64, 32, "FCVT.z.64to32"),
        ]),
        Code::SveFcvtlt => Route::Convert(&[(16, 32, "FCVTLT.16to32"), (32, 64, "FCVTLT.32to64")]),
        Code::SveFcvtltZ => {
            Route::Convert(&[(16, 32, "FCVTLT.z.16to32"), (32, 64, "FCVTLT.z.32to64")])
        }
        Code::SveFcvtnt => Route::Convert(&[(32, 16, "FCVTNT.32to16"), (64, 32, "FCVTNT.64to32")]),
        Code::SveFcvtntZ => {
            Route::Convert(&[(32, 16, "FCVTNT.z.32to16"), (64, 32, "FCVTNT.z.64to32")])
        }
        Code::SveFcvtx => Route::One("FCVTX"),
        Code::SveFcvtxZ => Route::One("FCVTX.z"),
        Code::SveFcvtxnt => Route::One("FCVTXNT"),
        Code::SveFcvtxntZ => Route::One("FCVTXNT.z"),
        Code::SveFcvtzs => Route::Convert(&[
            (16, 16, "FCVTZS.16to16"),
            (16, 32, "FCVTZS.16to32"),
            (16, 64, "FCVTZS.16to64"),
            (32, 32, "FCVTZS.32to32"),
            (32, 64, "FCVTZS.32to64"),
            (64, 32, "FCVTZS.64to32"),
            (64, 64, "FCVTZS.64to64"),
        ]),
        Code::SveFcvtzsZ => Route::Convert(&[
            (16, 16, "FCVTZS.z.16to16"),
            (16, 32, "FCVTZS.z.16to32"),
            (16, 64, "FCVTZS.z.16to64"),
            (32, 32, "FCVTZS.z.32to32"),
            (32, 64, "FCVTZS.z.32to64"),
            (64, 32, "FCVTZS.z.64to32"),
            (64, 64, "FCVTZS.z.64to64"),
        ]),
        Code::SveFcvtzu => Route::Convert(&[
            (16, 16, "FCVTZU.16to16"),
            (16, 32, "FCVTZU.16to32"),
            (16, 64, "FCVTZU.16to64"),
            (32, 32, "FCVTZU.32to32"),
            (32, 64, "FCVTZU.32to64"),
            (64, 32, "FCVTZU.64to32"),
            (64, 64, "FCVTZU.64to64"),
        ]),
        Code::SveFcvtzuZ => Route::Convert(&[
            (16, 16, "FCVTZU.z.16to16"),
            (16, 32, "FCVTZU.z.16to32"),
            (16, 64, "FCVTZU.z.16to64"),
            (32, 32, "FCVTZU.z.32to32"),
            (32, 64, "FCVTZU.z.32to64"),
            (64, 32, "FCVTZU.z.64to32"),
            (64, 64, "FCVTZU.z.64to64"),
        ]),
        Code::SveFdivZpzz => Route::One("FDIV.zpzz"),
        Code::SveFdivrZpzz => Route::One("FDIVR.zpzz"),
        Code::SveFlogbZ => Route::Sized(["FLOGB.z.h", "FLOGB.z.s", "FLOGB.z.d"]),
        Code::SveFlogbZpz => Route::Sized(["FLOGB.zpz.h", "FLOGB.zpz.s", "FLOGB.zpz.d"]),
        Code::SveFmadZpzzz => Route::One("FMAD.zpzzz"),
        Code::SveFmaxZpzi => Route::One("FMAX.zpzi"),
        Code::SveFmaxZpzz => Route::One("FMAX.zpzz"),
        Code::SveFmaxnmZpzi => Route::One("FMAXNM.zpzi"),
        Code::SveFmaxnmZpzz => Route::One("FMAXNM.zpzz"),
        Code::SveFmaxnmpZpzz => Route::One("FMAXNMP.zpzz"),
        Code::SveFmaxpZpzz => Route::One("FMAXP.zpzz"),
        Code::SveFminZpzi => Route::One("FMIN.zpzi"),
        Code::SveFminZpzz => Route::One("FMIN.zpzz"),
        Code::SveFminnmZpzi => Route::One("FMINNM.zpzi"),
        Code::SveFminnmZpzz => Route::One("FMINNM.zpzz"),
        Code::SveFminnmpZpzz => Route::One("FMINNMP.zpzz"),
        Code::SveFminpZpzz => Route::One("FMINP.zpzz"),
        Code::SveFmlaIdx => Route::One("FMLA.idx"),
        Code::SveFmlaZpzzz => Route::One("FMLA.zpzzz"),
        Code::SveFmlsIdx => Route::One("FMLS.idx"),
        Code::SveFmlsZpzzz => Route::One("FMLS.zpzzz"),
        Code::SveFmsbZpzzz => Route::One("FMSB.zpzzz"),
        Code::SveFmulIdx => Route::One("FMUL.idx"),
        Code::SveFmulZpzi => Route::One("FMUL.zpzi"),
        Code::SveFmulZpzz => Route::One("FMUL.zpzz"),
        Code::SveFmulZzz => Route::One("FMUL.zzz"),
        Code::SveFmulxZpzz => Route::One("FMULX.zpzz"),
        Code::SveFnmadZpzzz => Route::One("FNMAD.zpzzz"),
        Code::SveFnmlaZpzzz => Route::One("FNMLA.zpzzz"),
        Code::SveFnmlsZpzzz => Route::One("FNMLS.zpzzz"),
        Code::SveFnmsbZpzzz => Route::One("FNMSB.zpzzz"),
        Code::SveFsqrtZ => Route::One("FSQRT.z"),
        Code::SveFsqrtZpz => Route::One("FSQRT.zpz"),
        Code::SveFsubZpzi => Route::One("FSUB.zpzi"),
        Code::SveFsubZpzz => Route::One("FSUB.zpzz"),
        Code::SveFsubZzz => Route::One("FSUB.zzz"),
        Code::SveFsubrZpzi => Route::One("FSUBR.zpzi"),
        Code::SveFsubrZpzz => Route::One("FSUBR.zpzz"),
        Code::SveScvtf => Route::Convert(&[
            (16, 16, "SCVTF.16to16"),
            (32, 16, "SCVTF.32to16"),
            (32, 32, "SCVTF.32to32"),
            (32, 64, "SCVTF.32to64"),
            (64, 16, "SCVTF.64to16"),
            (64, 32, "SCVTF.64to32"),
            (64, 64, "SCVTF.64to64"),
        ]),
        Code::SveScvtfWiden => Route::Convert(&[
            (8, 16, "SCVTF.widen.8to16"),
            (16, 32, "SCVTF.widen.16to32"),
            (32, 64, "SCVTF.widen.32to64"),
        ]),
        Code::SveScvtfZ => Route::Convert(&[
            (16, 16, "SCVTF.z.16to16"),
            (32, 16, "SCVTF.z.32to16"),
            (32, 32, "SCVTF.z.32to32"),
            (32, 64, "SCVTF.z.32to64"),
            (64, 16, "SCVTF.z.64to16"),
            (64, 32, "SCVTF.z.64to32"),
            (64, 64, "SCVTF.z.64to64"),
        ]),
        Code::SveScvtflt => Route::Convert(&[
            (8, 16, "SCVTFLT.8to16"),
            (16, 32, "SCVTFLT.16to32"),
            (32, 64, "SCVTFLT.32to64"),
        ]),
        Code::SveUcvtf => Route::Convert(&[
            (16, 16, "UCVTF.16to16"),
            (32, 16, "UCVTF.32to16"),
            (32, 32, "UCVTF.32to32"),
            (32, 64, "UCVTF.32to64"),
            (64, 16, "UCVTF.64to16"),
            (64, 32, "UCVTF.64to32"),
            (64, 64, "UCVTF.64to64"),
        ]),
        Code::SveUcvtfWiden => Route::Convert(&[
            (8, 16, "UCVTF.widen.8to16"),
            (16, 32, "UCVTF.widen.16to32"),
            (32, 64, "UCVTF.widen.32to64"),
        ]),
        Code::SveUcvtfZ => Route::Convert(&[
            (16, 16, "UCVTF.z.16to16"),
            (32, 16, "UCVTF.z.32to16"),
            (32, 32, "UCVTF.z.32to32"),
            (32, 64, "UCVTF.z.32to64"),
            (64, 16, "UCVTF.z.64to16"),
            (64, 32, "UCVTF.z.64to32"),
            (64, 64, "UCVTF.z.64to64"),
        ]),
        Code::SveUcvtflt => Route::Convert(&[
            (8, 16, "UCVTFLT.8to16"),
            (16, 32, "UCVTFLT.16to32"),
            (32, 64, "UCVTFLT.32to64"),
        ]),
        _ => return None,
    })
}

/// The selected route and the form's element size: the wider side of a
/// conversion (whose source is operand 1 for the unpredicated widening
/// forms, operand 2 otherwise), else the destination element size.
#[cfg(feature = "arm64")]
fn selected(insn: &farm64::Instruction) -> Option<(&'static str, u16)> {
    use farm64::Code;
    let route = route(insn)?;
    let to = destination_bits(insn)?;
    let source = match insn.code() {
        Code::SveScvtfWiden | Code::SveUcvtfWiden | Code::SveScvtflt | Code::SveUcvtflt => 1,
        Code::SveFcvt
        | Code::SveFcvtZ
        | Code::SveFcvtnt
        | Code::SveFcvtntZ
        | Code::SveFcvtlt
        | Code::SveFcvtltZ
        | Code::SveFcvtx
        | Code::SveFcvtxZ
        | Code::SveFcvtxnt
        | Code::SveFcvtxntZ
        | Code::SveFcvtzs
        | Code::SveFcvtzsZ
        | Code::SveFcvtzu
        | Code::SveFcvtzuZ
        | Code::SveScvtf
        | Code::SveScvtfZ
        | Code::SveUcvtf
        | Code::SveUcvtfZ => 2,
        _ => 0,
    };
    if source != 0 {
        let farm64::Operand::Reg {
            arr: Some(from), ..
        } = insn.op(source)
        else {
            return None;
        };
        let from = from.element_bits();
        return Some((route.select(to, from)?, from.max(to)));
    }
    Some((route.select(to, 0)?, to))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_arith::program_for(selected(insn)?.0)
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    selected(insn).map(|(_, bits)| bits)
}
/// A representative form for each mnemonic: single precision for the
/// size-specialized routes, the narrowing/widening pair the top-half
/// conversions name, and the predicated vector form otherwise.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_arith::program_for(match name {
        "FLOGB" => "FLOGB.zpz.s",
        "FAMAX" => "FAMAX.s",
        "FAMIN" => "FAMIN.s",
        "FCLAMP" => "FCLAMP",
        "FCVTNT" => "FCVTNT.32to16",
        "FCVTLT" => "FCVTLT.16to32",
        "FCVTX" => "FCVTX",
        "FCVTXNT" => "FCVTXNT",
        "FSUBR" => "FSUBR.zpzz",
        "FDIVR" => "FDIVR.zpzz",
        "FNMLA" => "FNMLA.zpzzz",
        "FNMLS" => "FNMLS.zpzzz",
        "FMAD" => "FMAD.zpzzz",
        "FMSB" => "FMSB.zpzzz",
        "FNMAD" => "FNMAD.zpzzz",
        "FNMSB" => "FNMSB.zpzzz",
        _ => return None,
    })
}
