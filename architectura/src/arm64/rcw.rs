//! RCW decoded-form selection and operand plumbing. The RCW arithmetic,
//! RCWCheck protection checks and the guest atomic lease (prepare/finish of one
//! indivisible shareability-domain access) are authored in
//! `semantics/arm64/memext_rcw.asem`.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    bits: u16,
    soft: bool,
}
#[cfg(feature = "arm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<(u16, u8, bool)> {
    let f = form(i)?;
    Some((f.bits, f.kind, f.soft))
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (kind, bits, soft) = match insn.code() {
        Code::Rcwcas => (0, 64, false),
        Code::Rcwcasl => (0, 64, false),
        Code::Rcwcasa => (0, 64, false),
        Code::Rcwcasal => (0, 64, false),
        Code::Rcwcasp => (0, 128, false),
        Code::Rcwcaspl => (0, 128, false),
        Code::Rcwcaspa => (0, 128, false),
        Code::Rcwcaspal => (0, 128, false),
        Code::Rcwclrp => (1, 128, false),
        Code::Rcwclrpl => (1, 128, false),
        Code::Rcwclrpa => (1, 128, false),
        Code::Rcwclrpal => (1, 128, false),
        Code::Rcwsetp => (2, 128, false),
        Code::Rcwsetpl => (2, 128, false),
        Code::Rcwsetpa => (2, 128, false),
        Code::Rcwsetpal => (2, 128, false),
        Code::Rcwswpp => (3, 128, false),
        Code::Rcwswppl => (3, 128, false),
        Code::Rcwswppa => (3, 128, false),
        Code::Rcwswppal => (3, 128, false),
        Code::Rcwscas => (0, 64, true),
        Code::Rcwscasl => (0, 64, true),
        Code::Rcwscasa => (0, 64, true),
        Code::Rcwscasal => (0, 64, true),
        Code::Rcwscasp => (0, 128, true),
        Code::Rcwscaspl => (0, 128, true),
        Code::Rcwscaspa => (0, 128, true),
        Code::Rcwscaspal => (0, 128, true),
        Code::Rcwsclrp => (1, 128, true),
        Code::Rcwsclrpl => (1, 128, true),
        Code::Rcwsclrpa => (1, 128, true),
        Code::Rcwsclrpal => (1, 128, true),
        Code::Rcwssetp => (2, 128, true),
        Code::Rcwssetpl => (2, 128, true),
        Code::Rcwssetpa => (2, 128, true),
        Code::Rcwssetpal => (2, 128, true),
        Code::Rcwsswpp => (3, 128, true),
        Code::Rcwsswppl => (3, 128, true),
        Code::Rcwsswppa => (3, 128, true),
        Code::Rcwsswppal => (3, 128, true),
        Code::Rcwclr => (1, 64, false),
        Code::Rcwclrl => (1, 64, false),
        Code::Rcwclra => (1, 64, false),
        Code::Rcwclral => (1, 64, false),
        Code::Rcwswp => (3, 64, false),
        Code::Rcwswpl => (3, 64, false),
        Code::Rcwswpa => (3, 64, false),
        Code::Rcwswpal => (3, 64, false),
        Code::Rcwset => (2, 64, false),
        Code::Rcwsetl => (2, 64, false),
        Code::Rcwseta => (2, 64, false),
        Code::Rcwsetal => (2, 64, false),
        Code::Rcwsclr => (1, 64, true),
        Code::Rcwsclrl => (1, 64, true),
        Code::Rcwsclra => (1, 64, true),
        Code::Rcwsclral => (1, 64, true),
        Code::Rcwsswp => (3, 64, true),
        Code::Rcwsswpl => (3, 64, true),
        Code::Rcwsswpa => (3, 64, true),
        Code::Rcwsswpal => (3, 64, true),
        Code::Rcwsset => (2, 64, true),
        Code::Rcwssetl => (2, 64, true),
        Code::Rcwsseta => (2, 64, true),
        Code::Rcwssetal => (2, 64, true),
        _ => return None,
    };
    Some(Form { kind, bits, soft })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    Some(program(form(insn)?))
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    form(insn)?;
    let mut o = Vec::new();
    for i in 0..insn.op_count() {
        o.push(crate::arm64::decode::convert_operand(insn, i).ok()?);
    }
    o.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(o)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    let (kind, bits, soft) = match n {
        "RCWCAS" => (0, 64, false),
        "RCWCASL" => (0, 64, false),
        "RCWCASA" => (0, 64, false),
        "RCWCASAL" => (0, 64, false),
        "RCWCASP" => (0, 128, false),
        "RCWCASPL" => (0, 128, false),
        "RCWCASPA" => (0, 128, false),
        "RCWCASPAL" => (0, 128, false),
        "RCWCLRP" => (1, 128, false),
        "RCWCLRPL" => (1, 128, false),
        "RCWCLRPA" => (1, 128, false),
        "RCWCLRPAL" => (1, 128, false),
        "RCWSETP" => (2, 128, false),
        "RCWSETPL" => (2, 128, false),
        "RCWSETPA" => (2, 128, false),
        "RCWSETPAL" => (2, 128, false),
        "RCWSWPP" => (3, 128, false),
        "RCWSWPPL" => (3, 128, false),
        "RCWSWPPA" => (3, 128, false),
        "RCWSWPPAL" => (3, 128, false),
        "RCWSCAS" => (0, 64, true),
        "RCWSCASL" => (0, 64, true),
        "RCWSCASA" => (0, 64, true),
        "RCWSCASAL" => (0, 64, true),
        "RCWSCASP" => (0, 128, true),
        "RCWSCASPL" => (0, 128, true),
        "RCWSCASPA" => (0, 128, true),
        "RCWSCASPAL" => (0, 128, true),
        "RCWSCLRP" => (1, 128, true),
        "RCWSCLRPL" => (1, 128, true),
        "RCWSCLRPA" => (1, 128, true),
        "RCWSCLRPAL" => (1, 128, true),
        "RCWSSETP" => (2, 128, true),
        "RCWSSETPL" => (2, 128, true),
        "RCWSSETPA" => (2, 128, true),
        "RCWSSETPAL" => (2, 128, true),
        "RCWSSWPP" => (3, 128, true),
        "RCWSSWPPL" => (3, 128, true),
        "RCWSSWPPA" => (3, 128, true),
        "RCWSSWPPAL" => (3, 128, true),
        "RCWCLR" => (1, 64, false),
        "RCWCLRL" => (1, 64, false),
        "RCWCLRA" => (1, 64, false),
        "RCWCLRAL" => (1, 64, false),
        "RCWSWP" => (3, 64, false),
        "RCWSWPL" => (3, 64, false),
        "RCWSWPA" => (3, 64, false),
        "RCWSWPAL" => (3, 64, false),
        "RCWSET" => (2, 64, false),
        "RCWSETL" => (2, 64, false),
        "RCWSETA" => (2, 64, false),
        "RCWSETAL" => (2, 64, false),
        "RCWSCLR" => (1, 64, true),
        "RCWSCLRL" => (1, 64, true),
        "RCWSCLRA" => (1, 64, true),
        "RCWSCLRAL" => (1, 64, true),
        "RCWSSWP" => (3, 64, true),
        "RCWSSWPL" => (3, 64, true),
        "RCWSSWPA" => (3, 64, true),
        "RCWSSWPAL" => (3, 64, true),
        "RCWSSET" => (2, 64, true),
        "RCWSSETL" => (2, 64, true),
        "RCWSSETA" => (2, 64, true),
        "RCWSSETAL" => (2, 64, true),
        _ => return None,
    };
    Some(program(Form { kind, bits, soft }))
}
fn program(f: Form) -> &'static SemProgram {
    crate::arm64::programs::memext_rcw::program_for(route(f.kind, f.bits, f.soft))
        .expect("every RCW form has a generated route")
}
/// The generated route for an RCW form; the A/L ordering variants share it.
pub(crate) fn route(kind: u8, bits: u16, soft: bool) -> &'static str {
    const ROUTES: [[[&str; 2]; 4]; 2] = [
        [
            ["RCWCAS", "RCWCASP"],
            ["RCWCLR", "RCWCLRP"],
            ["RCWSET", "RCWSETP"],
            ["RCWSWP", "RCWSWPP"],
        ],
        [
            ["RCWSCAS", "RCWSCASP"],
            ["RCWSCLR", "RCWSCLRP"],
            ["RCWSSET", "RCWSSETP"],
            ["RCWSSWP", "RCWSSWPP"],
        ],
    ];
    ROUTES[usize::from(soft)][usize::from(kind)][usize::from(bits == 128)]
}
