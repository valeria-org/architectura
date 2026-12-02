//! MOPS decoded-form selection, operand plumbing and the host-side stage
//! policy evaluator used by guest bindings. The parameter formatting,
//! restartable stage progress, GPR/NZCV results (including prologue fault
//! unformatting) and the staged memory binding are authored in
//! `semantics/arm64/memext_mops.asem`.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    stage: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagePolicy {
    pub option_a: bool,
    pub forward_nonoverlap: bool,
    pub pre_bytes: u64,
    pub post_bytes: u64,
    pub block_bytes: u64,
    pub zero_size_check: bool,
    pub stage_zero_size_check: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageError {
    InvalidPolicy,
    InvalidEncoding,
    Undefined,
    MismatchedOption,
    MismatchedEpilogue,
    Alignment,
}
#[cfg(feature = "arm64")]
pub fn decoded_kind_stage(word: u32) -> Option<(u8, u8)> {
    let bytes = word.to_le_bytes();
    let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
    let f = form(&i)?;
    Some((f.kind, f.stage))
}
impl StagePolicy {
    #[cfg(feature = "arm64")]
    pub fn controls(self, word: u32) -> Result<(bool, bool), StageError> {
        let (kind, _) = decoded_kind_stage(word).ok_or(StageError::InvalidEncoding)?;
        if self.block_bytes == 0
            || self.block_bytes > 65536
            || kind >= 3 && !self.block_bytes.is_multiple_of(16)
        {
            return Err(StageError::InvalidPolicy);
        }
        let d = word & 31;
        let n = word >> 5 & 31;
        let s = word >> 16 & 31;
        if d == 31 || n == 31 || kind < 2 && s == 31 || d == n || kind != 4 && (d == s || n == s) {
            return Err(StageError::Undefined);
        }
        Ok((self.option_a, self.forward_nonoverlap))
    }
    #[cfg(feature = "arm64")]
    pub fn quota(
        self,
        word: u32,
        destination: u64,
        size: u64,
        nzcv: u8,
        option_a: bool,
        forward: bool,
    ) -> Result<u64, StageError> {
        let (kind, stage) = decoded_kind_stage(word).ok_or(StageError::InvalidEncoding)?;
        self.controls(word)?;
        let remaining = if option_a && forward {
            size.wrapping_neg()
        } else {
            size
        };
        let post = self.post_bytes.min(remaining);
        let quota = match stage {
            0 => self.pre_bytes.min(remaining),
            1 => remaining - post,
            _ => remaining,
        };
        if stage != 0
            && (quota != 0 || self.stage_zero_size_check)
            && (remaining != 0 || self.zero_size_check)
            && option_a != (nzcv & 2 == 0)
        {
            return Err(StageError::MismatchedOption);
        }
        if stage == 2 && remaining != post {
            return Err(StageError::MismatchedEpilogue);
        }
        let address = if option_a && forward {
            destination.wrapping_add(size)
        } else {
            destination
        };
        if kind >= 3
            && ((remaining != 0 && (quota != 0 || self.stage_zero_size_check) && address & 15 != 0)
                || (quota != 0 || self.stage_zero_size_check) && size & 15 != 0
                || quota & 15 != 0)
        {
            return Err(StageError::Alignment);
        }
        Ok(quota)
    }
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (kind, stage) = match insn.code() {
        Code::Cpyfp => (0, 0),
        Code::Cpyfpwt => (0, 0),
        Code::Cpyfprt => (0, 0),
        Code::Cpyfpt => (0, 0),
        Code::Cpyfpwn => (0, 0),
        Code::Cpyfpwtwn => (0, 0),
        Code::Cpyfprtwn => (0, 0),
        Code::Cpyfptwn => (0, 0),
        Code::Cpyfprn => (0, 0),
        Code::Cpyfpwtrn => (0, 0),
        Code::Cpyfprtrn => (0, 0),
        Code::Cpyfptrn => (0, 0),
        Code::Cpyfpn => (0, 0),
        Code::Cpyfpwtn => (0, 0),
        Code::Cpyfprtn => (0, 0),
        Code::Cpyfptn => (0, 0),
        Code::Cpyfm => (0, 1),
        Code::Cpyfmwt => (0, 1),
        Code::Cpyfmrt => (0, 1),
        Code::Cpyfmt => (0, 1),
        Code::Cpyfmwn => (0, 1),
        Code::Cpyfmwtwn => (0, 1),
        Code::Cpyfmrtwn => (0, 1),
        Code::Cpyfmtwn => (0, 1),
        Code::Cpyfmrn => (0, 1),
        Code::Cpyfmwtrn => (0, 1),
        Code::Cpyfmrtrn => (0, 1),
        Code::Cpyfmtrn => (0, 1),
        Code::Cpyfmn => (0, 1),
        Code::Cpyfmwtn => (0, 1),
        Code::Cpyfmrtn => (0, 1),
        Code::Cpyfmtn => (0, 1),
        Code::Cpyfe => (0, 2),
        Code::Cpyfewt => (0, 2),
        Code::Cpyfert => (0, 2),
        Code::Cpyfet => (0, 2),
        Code::Cpyfewn => (0, 2),
        Code::Cpyfewtwn => (0, 2),
        Code::Cpyfertwn => (0, 2),
        Code::Cpyfetwn => (0, 2),
        Code::Cpyfern => (0, 2),
        Code::Cpyfewtrn => (0, 2),
        Code::Cpyfertrn => (0, 2),
        Code::Cpyfetrn => (0, 2),
        Code::Cpyfen => (0, 2),
        Code::Cpyfewtn => (0, 2),
        Code::Cpyfertn => (0, 2),
        Code::Cpyfetn => (0, 2),
        Code::Setp => (2, 0),
        Code::Setpt => (2, 0),
        Code::Setpn => (2, 0),
        Code::Setptn => (2, 0),
        Code::Setm => (2, 1),
        Code::Setmt => (2, 1),
        Code::Setmn => (2, 1),
        Code::Setmtn => (2, 1),
        Code::Sete => (2, 2),
        Code::Setet => (2, 2),
        Code::Seten => (2, 2),
        Code::Setetn => (2, 2),
        Code::Cpyp => (1, 0),
        Code::Cpypwt => (1, 0),
        Code::Cpyprt => (1, 0),
        Code::Cpypt => (1, 0),
        Code::Cpypwn => (1, 0),
        Code::Cpypwtwn => (1, 0),
        Code::Cpyprtwn => (1, 0),
        Code::Cpyptwn => (1, 0),
        Code::Cpyprn => (1, 0),
        Code::Cpypwtrn => (1, 0),
        Code::Cpyprtrn => (1, 0),
        Code::Cpyptrn => (1, 0),
        Code::Cpypn => (1, 0),
        Code::Cpypwtn => (1, 0),
        Code::Cpyprtn => (1, 0),
        Code::Cpyptn => (1, 0),
        Code::Cpym => (1, 1),
        Code::Cpymwt => (1, 1),
        Code::Cpymrt => (1, 1),
        Code::Cpymt => (1, 1),
        Code::Cpymwn => (1, 1),
        Code::Cpymwtwn => (1, 1),
        Code::Cpymrtwn => (1, 1),
        Code::Cpymtwn => (1, 1),
        Code::Cpymrn => (1, 1),
        Code::Cpymwtrn => (1, 1),
        Code::Cpymrtrn => (1, 1),
        Code::Cpymtrn => (1, 1),
        Code::Cpymn => (1, 1),
        Code::Cpymwtn => (1, 1),
        Code::Cpymrtn => (1, 1),
        Code::Cpymtn => (1, 1),
        Code::Cpye => (1, 2),
        Code::Cpyewt => (1, 2),
        Code::Cpyert => (1, 2),
        Code::Cpyet => (1, 2),
        Code::Cpyewn => (1, 2),
        Code::Cpyewtwn => (1, 2),
        Code::Cpyertwn => (1, 2),
        Code::Cpyetwn => (1, 2),
        Code::Cpyern => (1, 2),
        Code::Cpyewtrn => (1, 2),
        Code::Cpyertrn => (1, 2),
        Code::Cpyetrn => (1, 2),
        Code::Cpyen => (1, 2),
        Code::Cpyewtn => (1, 2),
        Code::Cpyertn => (1, 2),
        Code::Cpyetn => (1, 2),
        Code::Setgp => (3, 0),
        Code::Setgpt => (3, 0),
        Code::Setgpn => (3, 0),
        Code::Setgptn => (3, 0),
        Code::Setgm => (3, 1),
        Code::Setgmt => (3, 1),
        Code::Setgmn => (3, 1),
        Code::Setgmtn => (3, 1),
        Code::Setge => (3, 2),
        Code::Setget => (3, 2),
        Code::Setgen => (3, 2),
        Code::Setgetn => (3, 2),
        Code::SetgopMops => (4, 0),
        Code::SetgoptMops => (4, 0),
        Code::SetgopnMops => (4, 0),
        Code::SetgoptnMops => (4, 0),
        Code::SetgomMops => (4, 1),
        Code::SetgomtMops => (4, 1),
        Code::SetgomnMops => (4, 1),
        Code::SetgomtnMops => (4, 1),
        Code::SetgoeMops => (4, 2),
        Code::SetgoetMops => (4, 2),
        Code::SetgoenMops => (4, 2),
        Code::SetgoetnMops => (4, 2),
        _ => return None,
    };
    Some(Form { kind, stage })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    Some(program(form(insn)?))
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let mut out = Vec::new();
    for i in 0..if f.kind == 4 { 2 } else { 3 } {
        let op = crate::arm64::decode::convert_operand(insn, i).ok()?;
        out.push(if let architectura_core::OperandView::Memory(m) = op {
            architectura_core::OperandView::Register(m.base?)
        } else {
            op
        });
    }
    // Uniform layout: destination, source/value, count, exact encoding.
    if f.kind == 4 {
        out.insert(
            1,
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
        );
    } else if f.kind >= 2 {
        out.swap(1, 2);
    }
    out.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let (kind, stage) = match name {
        "CPYFP" => (0, 0),
        "CPYFPWT" => (0, 0),
        "CPYFPRT" => (0, 0),
        "CPYFPT" => (0, 0),
        "CPYFPWN" => (0, 0),
        "CPYFPWTWN" => (0, 0),
        "CPYFPRTWN" => (0, 0),
        "CPYFPTWN" => (0, 0),
        "CPYFPRN" => (0, 0),
        "CPYFPWTRN" => (0, 0),
        "CPYFPRTRN" => (0, 0),
        "CPYFPTRN" => (0, 0),
        "CPYFPN" => (0, 0),
        "CPYFPWTN" => (0, 0),
        "CPYFPRTN" => (0, 0),
        "CPYFPTN" => (0, 0),
        "CPYFM" => (0, 1),
        "CPYFMWT" => (0, 1),
        "CPYFMRT" => (0, 1),
        "CPYFMT" => (0, 1),
        "CPYFMWN" => (0, 1),
        "CPYFMWTWN" => (0, 1),
        "CPYFMRTWN" => (0, 1),
        "CPYFMTWN" => (0, 1),
        "CPYFMRN" => (0, 1),
        "CPYFMWTRN" => (0, 1),
        "CPYFMRTRN" => (0, 1),
        "CPYFMTRN" => (0, 1),
        "CPYFMN" => (0, 1),
        "CPYFMWTN" => (0, 1),
        "CPYFMRTN" => (0, 1),
        "CPYFMTN" => (0, 1),
        "CPYFE" => (0, 2),
        "CPYFEWT" => (0, 2),
        "CPYFERT" => (0, 2),
        "CPYFET" => (0, 2),
        "CPYFEWN" => (0, 2),
        "CPYFEWTWN" => (0, 2),
        "CPYFERTWN" => (0, 2),
        "CPYFETWN" => (0, 2),
        "CPYFERN" => (0, 2),
        "CPYFEWTRN" => (0, 2),
        "CPYFERTRN" => (0, 2),
        "CPYFETRN" => (0, 2),
        "CPYFEN" => (0, 2),
        "CPYFEWTN" => (0, 2),
        "CPYFERTN" => (0, 2),
        "CPYFETN" => (0, 2),
        "SETP" => (2, 0),
        "SETPT" => (2, 0),
        "SETPN" => (2, 0),
        "SETPTN" => (2, 0),
        "SETM" => (2, 1),
        "SETMT" => (2, 1),
        "SETMN" => (2, 1),
        "SETMTN" => (2, 1),
        "SETE" => (2, 2),
        "SETET" => (2, 2),
        "SETEN" => (2, 2),
        "SETETN" => (2, 2),
        "CPYP" => (1, 0),
        "CPYPWT" => (1, 0),
        "CPYPRT" => (1, 0),
        "CPYPT" => (1, 0),
        "CPYPWN" => (1, 0),
        "CPYPWTWN" => (1, 0),
        "CPYPRTWN" => (1, 0),
        "CPYPTWN" => (1, 0),
        "CPYPRN" => (1, 0),
        "CPYPWTRN" => (1, 0),
        "CPYPRTRN" => (1, 0),
        "CPYPTRN" => (1, 0),
        "CPYPN" => (1, 0),
        "CPYPWTN" => (1, 0),
        "CPYPRTN" => (1, 0),
        "CPYPTN" => (1, 0),
        "CPYM" => (1, 1),
        "CPYMWT" => (1, 1),
        "CPYMRT" => (1, 1),
        "CPYMT" => (1, 1),
        "CPYMWN" => (1, 1),
        "CPYMWTWN" => (1, 1),
        "CPYMRTWN" => (1, 1),
        "CPYMTWN" => (1, 1),
        "CPYMRN" => (1, 1),
        "CPYMWTRN" => (1, 1),
        "CPYMRTRN" => (1, 1),
        "CPYMTRN" => (1, 1),
        "CPYMN" => (1, 1),
        "CPYMWTN" => (1, 1),
        "CPYMRTN" => (1, 1),
        "CPYMTN" => (1, 1),
        "CPYE" => (1, 2),
        "CPYEWT" => (1, 2),
        "CPYERT" => (1, 2),
        "CPYET" => (1, 2),
        "CPYEWN" => (1, 2),
        "CPYEWTWN" => (1, 2),
        "CPYERTWN" => (1, 2),
        "CPYETWN" => (1, 2),
        "CPYERN" => (1, 2),
        "CPYEWTRN" => (1, 2),
        "CPYERTRN" => (1, 2),
        "CPYETRN" => (1, 2),
        "CPYEN" => (1, 2),
        "CPYEWTN" => (1, 2),
        "CPYERTN" => (1, 2),
        "CPYETN" => (1, 2),
        "SETGP" => (3, 0),
        "SETGPT" => (3, 0),
        "SETGPN" => (3, 0),
        "SETGPTN" => (3, 0),
        "SETGM" => (3, 1),
        "SETGMT" => (3, 1),
        "SETGMN" => (3, 1),
        "SETGMTN" => (3, 1),
        "SETGE" => (3, 2),
        "SETGET" => (3, 2),
        "SETGEN" => (3, 2),
        "SETGETN" => (3, 2),
        "SETGOP" => (4, 0),
        "SETGOPT" => (4, 0),
        "SETGOPN" => (4, 0),
        "SETGOPTN" => (4, 0),
        "SETGOM" => (4, 1),
        "SETGOMT" => (4, 1),
        "SETGOMN" => (4, 1),
        "SETGOMTN" => (4, 1),
        "SETGOE" => (4, 2),
        "SETGOET" => (4, 2),
        "SETGOEN" => (4, 2),
        "SETGOETN" => (4, 2),
        _ => return None,
    };
    Some(program(Form { kind, stage }))
}
fn program(f: Form) -> &'static SemProgram {
    crate::arm64::programs::memext_mops::program_for(route(f.kind, f.stage))
        .expect("every MOPS form has a generated route")
}
/// The generated route for a MOPS form; the read/write/non-temporal/
/// unprivileged option variants share their stage route.
pub(crate) fn route(kind: u8, stage: u8) -> &'static str {
    const ROUTES: [[&str; 3]; 5] = [
        ["CPYFP", "CPYFM", "CPYFE"],
        ["CPYP", "CPYM", "CPYE"],
        ["SETP", "SETM", "SETE"],
        ["SETGP", "SETGM", "SETGE"],
        ["SETGOP", "SETGOM", "SETGOE"],
    ];
    ROUTES[usize::from(kind)][usize::from(stage)]
}
