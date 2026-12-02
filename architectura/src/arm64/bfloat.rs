//! BF16 vector arithmetic and the FEAT_FHM FMLAL/FMLSL family: decoded-form
//! selection for the generated `semantics/arm64/bf_vector_arith.asem`
//! programs, and the allocation-free `Route` name builder the BF16/matrix/
//! complex/LSFE dispatchers share.
use architectura_core::SemProgram;
/// A generated-route name assembled without allocating (for example
/// `LDFMAXNM.64`), resolved through one generated module's `program_for`.
pub(crate) struct Route {
    bytes: [u8; 64],
    len: usize,
}
impl Route {
    pub(crate) const fn new() -> Self {
        Self {
            bytes: [0; 64],
            len: 0,
        }
    }
    pub(crate) fn push(mut self, part: &str) -> Self {
        let end = self.len + part.len();
        self.bytes[self.len..end].copy_from_slice(part.as_bytes());
        self.len = end;
        self
    }
    pub(crate) fn number(mut self, value: u32) -> Self {
        let mut digits = [0u8; 10];
        let mut count = 0;
        let mut rest = value;
        loop {
            digits[count] = b'0' + (rest % 10) as u8;
            count += 1;
            rest /= 10;
            if rest == 0 {
                break;
            }
        }
        for digit in digits[..count].iter().rev() {
            self.bytes[self.len] = *digit;
            self.len += 1;
        }
        self
    }
    pub(crate) fn lookup(
        &self,
        program_for: fn(&str) -> Option<&'static SemProgram>,
    ) -> Option<&'static SemProgram> {
        program_for(core::str::from_utf8(&self.bytes[..self.len]).ok()?)
    }
}
#[derive(Clone, Copy)]
struct Form {
    selector: u8,
    #[cfg(feature = "arm64")]
    bits: u16,
    mode: u8,
    count: u8,
    first_count: u8,
    second_count: u8,
    predicated: bool,
    index: Option<u8>,
    top: bool,
    subtract: bool,
    width: u16,
    matrix: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand};
    let mode = match insn.code() {
        Code::FmlalVec
        | Code::Fmlal2Vec
        | Code::FmlslVec
        | Code::Fmlsl2Vec
        | Code::BfdotVec
        | Code::BfdotIdx
        | Code::BfmmlaVec
        | Code::BfmlalbVec
        | Code::BfmlaltVec => 0,
        Code::SveFmlalb
        | Code::SveFmlalt
        | Code::SveFmlslb
        | Code::SveFmlslt
        | Code::SveFmlalbIdx
        | Code::SveFmlaltIdx
        | Code::SveFmlslbIdx
        | Code::SveFmlsltIdx
        | Code::SveBfdot
        | Code::SveBfdotIdx
        | Code::SveBfmlalb
        | Code::SveBfmlalt
        | Code::SveBfmlalbIdx
        | Code::SveBfmlaltIdx
        | Code::SveBfmlaIdx
        | Code::SveBfmlsIdx
        | Code::SveBfmulIdx
        | Code::SveBfaddZzz
        | Code::SveBfsubZzz
        | Code::SveBfmulZzz
        | Code::SveBfaddZpzz
        | Code::SveBfsubZpzz
        | Code::SveBfmulZpzz
        | Code::SveBfmaxnmZpzz
        | Code::SveBfminnmZpzz
        | Code::SveBfmaxZpzz
        | Code::SveBfminZpzz
        | Code::SveBfmlaZpzzz
        | Code::SveBfmlsZpzzz
        | Code::SveBfclamp
        | Code::SveBfmlslb
        | Code::SveBfmlslt
        | Code::SveBfmlslbIdx
        | Code::SveBfmlsltIdx
        | Code::SveBfmmla => 1,
        Code::SmeBfclampMV2
        | Code::SmeBfclampMV4
        | Code::SmeBfmaxMVS2
        | Code::SmeBfmaxMVS4
        | Code::SmeBfminMVS2
        | Code::SmeBfminMVS4
        | Code::SmeBfmaxnmMVS2
        | Code::SmeBfmaxnmMVS4
        | Code::SmeBfminnmMVS2
        | Code::SmeBfminnmMVS4
        | Code::SmeBfmulMV2
        | Code::SmeBfmulMV4
        | Code::SmeBfmulMVS2
        | Code::SmeBfmulMVS4
        | Code::SmeBfmaxMV2
        | Code::SmeBfmaxMV4
        | Code::SmeBfminMV2
        | Code::SmeBfminMV4
        | Code::SmeBfmaxnmMV2
        | Code::SmeBfmaxnmMV4
        | Code::SmeBfminnmMV2
        | Code::SmeBfminnmMV4 => 2,
        _ => return None,
    };
    let name = insn.mnemonic().name();
    let selector = match name {
        "bfadd" => 0,
        "bfsub" => 1,
        "bfmul" => 2,
        "bfmla" | "bfmls" => 3,
        "bfmax" => 4,
        "bfmin" => 5,
        "bfmaxnm" => 6,
        "bfminnm" => 7,
        "bfdot" | "bfmmla" => 8,
        "bfmlalb" | "bfmlalt" | "bfmlslb" | "bfmlslt" => 9,
        "bfclamp" => 10,
        "fmlal" | "fmlal2" | "fmlsl" | "fmlsl2" | "fmlalb" | "fmlalt" | "fmlslb" | "fmlslt" => 12,
        _ => return None,
    };
    let (bits, count, width) = match insn.op(0) {
        Operand::Reg { arr: Some(a), .. } => (
            a.element_bits(),
            1,
            if a.is_scalable() {
                2048
            } else {
                a.element_bits() * u16::from(a.element_count())
            },
        ),
        Operand::SveVecGroup {
            arr: Some(a),
            count,
            ..
        } => (a.element_bits(), count, 2048),
        _ => return None,
    };
    let group_count = |op| match insn.op(op) {
        Operand::SveVecGroup { count, .. } => count,
        _ => 1,
    };
    let predicated = matches!(insn.op(1), Operand::Reg { pred: Some(_), .. });
    Some(Form {
        selector,
        bits,
        mode,
        count,
        first_count: group_count(if predicated { 2 } else { 1 }),
        second_count: group_count(if predicated { 3 } else { 2 }),
        predicated,
        index: match insn.op(if predicated { 3 } else { 2 }) {
            Operand::Reg { lane, .. } => lane,
            _ => None,
        },
        top: name.ends_with('t') || name.ends_with('2'),
        subtract: name.starts_with("bfmls") || name.starts_with("fmls"),
        width,
        matrix: name == "bfmmla",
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
        let name = crate::arm64::ARM64_SEMANTICS
            [usize::from(crate::arm64::decode::sem_index_for_mnemonic(insn.mnemonic())?.get())]
        .mnemonic;
        Some(crate::arm64::programs::neon_vector_state::vector_overlap(p, &view, name).unwrap_or(p))
    } else {
        Some(p)
    }
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let selector = match name {
        "BFADD" => 0,
        "BFSUB" => 1,
        "BFMUL" => 2,
        "BFMLA" | "BFMLS" => 3,
        "BFMAX" => 4,
        "BFMIN" => 5,
        "BFMAXNM" => 6,
        "BFMINNM" => 7,
        "BFDOT" | "BFMMLA" => 8,
        "BFMLALB" | "BFMLALT" | "BFMLSLB" | "BFMLSLT" => 9,
        "BFCLAMP" => 10,
        "FMLSLB" | "FMLSLT" | "FMLAL2" | "FMLSL2" => 12,
        _ => return None,
    };
    program(prototype_form(name, selector))
}
fn prototype_form(name: &str, selector: u8) -> Form {
    Form {
        selector,
        #[cfg(feature = "arm64")]
        bits: if matches!(selector, 8 | 9 | 12) {
            32
        } else {
            16
        },
        mode: if name.ends_with('2') { 0 } else { 1 },
        count: 1,
        first_count: 1,
        second_count: 1,
        predicated: false,
        index: None,
        top: name.ends_with('T') || name.ends_with('2'),
        subtract: name.starts_with("BFMLS") || name.starts_with("FMLS"),
        width: if name.ends_with('2') { 128 } else { 2048 },
        matrix: name == "BFMMLA",
    }
}
/// The generated `semantics/arm64/bf_vector_arith.asem` route for a form:
/// the canonical mnemonic, then the fixed V width (`FMLAL2.128`), `.sve`
/// (`.p` when predicated) or the SME2 group (`.x4`, `.single` for a single
/// second source), then `.idx` for an indexed form (the element index is
/// read from operand 2's decoded lane).
fn program(f: Form) -> Option<&'static SemProgram> {
    let mnemonic = match (f.selector, f.mode, f.top, f.subtract) {
        (12, 0, top, subtract) => match (subtract, top) {
            (false, false) => "FMLAL",
            (false, true) => "FMLAL2",
            (true, false) => "FMLSL",
            (true, true) => "FMLSL2",
        },
        (12, _, top, subtract) => match (subtract, top) {
            (false, false) => "FMLALB",
            (false, true) => "FMLALT",
            (true, false) => "FMLSLB",
            (true, true) => "FMLSLT",
        },
        (9, _, top, subtract) => match (subtract, top) {
            (false, false) => "BFMLALB",
            (false, true) => "BFMLALT",
            (true, false) => "BFMLSLB",
            (true, true) => "BFMLSLT",
        },
        (8, ..) if f.matrix => "BFMMLA",
        (8, ..) => "BFDOT",
        (3, _, _, true) => "BFMLS",
        (3, ..) => "BFMLA",
        (0, ..) => "BFADD",
        (1, ..) => "BFSUB",
        (2, ..) => "BFMUL",
        (4, ..) => "BFMAX",
        (5, ..) => "BFMIN",
        (6, ..) => "BFMAXNM",
        (7, ..) => "BFMINNM",
        _ => "BFCLAMP",
    };
    let route = Route::new().push(mnemonic);
    let route = match f.mode {
        0 => route.push(".").number(f.width.into()),
        1 if f.predicated => route.push(".sve.p"),
        1 => route.push(".sve"),
        _ => route.push(".x").number(f.count.into()).push(
            if f.second_count == 1 && f.first_count != 1 {
                ".single"
            } else {
                ""
            },
        ),
    };
    route
        .push(if f.index.is_some() { ".idx" } else { "" })
        .lookup(crate::arm64::programs::bf_vector_arith::program_for)
}
