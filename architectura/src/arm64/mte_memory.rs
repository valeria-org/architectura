//! MTE allocation-tag memory and data/tag store sequences: decoded-form
//! selection and operand plumbing. The address, tag-insertion, nibble-order,
//! data-packing and writeback graphs are authored in
//! `semantics/arm64/memext_mte_memory.asem`; guest bindings retain the MTE
//! access descriptors and fault detail.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    writeback: bool,
}
#[cfg(feature = "arm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<(u8, bool, bool)> {
    let f = form(i)?;
    let post = (0..i.op_count()).any(|n| {
        matches!(
            i.op(n),
            farm64::Operand::MemImm {
                mode: farm64::MemIndexMode::PostImm,
                ..
            }
        )
    });
    Some((f.kind, f.writeback, post))
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (kind, writeback) = match insn.code() {
        Code::LdgOff => (0, false),
        Code::StgOff => (1, false),
        Code::StgPre | Code::StgPost => (1, true),
        Code::StzgOff => (2, false),
        Code::StzgPre | Code::StzgPost => (2, true),
        Code::St2gOff => (3, false),
        Code::St2gPre | Code::St2gPost => (3, true),
        Code::Stz2gOff => (4, false),
        Code::Stz2gPre | Code::Stz2gPost => (4, true),
        Code::StgpOff => (5, false),
        Code::StgpPre | Code::StgpPost => (5, true),
        Code::Ldgm => (6, false),
        Code::Stgm => (7, false),
        Code::Stzgm => (8, false),
        _ => return None,
    };
    Some(Form { kind, writeback })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    Some(program(f))
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let mem = usize::from(f.kind == 5) + 1;
    let mut ops = Vec::new();
    for i in 0..=mem {
        ops.push(crate::arm64::decode::convert_operand(insn, i).ok()?);
    }
    let architectura_core::OperandView::Memory(m) = &ops[mem] else {
        return None;
    };
    let base = m.base?;
    ops.push(architectura_core::OperandView::Register(base));
    ops.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(ops)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let kind = match name {
        "LDG" => 0,
        "STG" => 1,
        "STZG" => 2,
        "ST2G" => 3,
        "STZ2G" => 4,
        "STGP" => 5,
        "LDGM" => 6,
        "STGM" => 7,
        "STZGM" => 8,
        _ => return None,
    };
    Some(program(Form {
        kind,
        writeback: false,
    }))
}
fn program(f: Form) -> &'static SemProgram {
    crate::arm64::programs::memext_mte_memory::program_for(route(f.kind, f.writeback))
        .expect("every MTE tag-memory form has a generated route")
}
/// The generated route for an MTE tag-memory form; pre- and post-index
/// share the writeback route.
pub(crate) fn route(kind: u8, writeback: bool) -> &'static str {
    const ROUTES: [[&str; 2]; 9] = [
        ["LDG", "LDG"],
        ["STG", "STG_WB"],
        ["STZG", "STZG_WB"],
        ["ST2G", "ST2G_WB"],
        ["STZ2G", "STZ2G_WB"],
        ["STGP", "STGP_WB"],
        ["LDGM", "LDGM"],
        ["STGM", "STGM"],
        ["STZGM", "STZGM"],
    ];
    ROUTES[usize::from(kind)][usize::from(writeback)]
}
