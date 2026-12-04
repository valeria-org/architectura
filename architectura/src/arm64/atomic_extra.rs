//! Unprivileged integer atomics and exclusive-monitor transfers: decoded-form
//! selection (including the effective A/L ordering) and operand plumbing. The
//! semantics are authored in `semantics/arm64/memext_atomic_extra.asem`.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    bits: u16,
    acquire: bool,
    release: bool,
    load_barrier_read_excluded: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (kind, bits) = match insn.code() {
        Code::Ldtadd32 => (0, 32),
        Code::Ldtadd64 => (0, 64),
        Code::Ldtaddl32 => (0, 32),
        Code::Ldtaddl64 => (0, 64),
        Code::Ldtadda32 => (0, 32),
        Code::Ldtadda64 => (0, 64),
        Code::Ldtaddal32 => (0, 32),
        Code::Ldtaddal64 => (0, 64),
        Code::Ldtclr32 => (1, 32),
        Code::Ldtclr64 => (1, 64),
        Code::Ldtclrl32 => (1, 32),
        Code::Ldtclrl64 => (1, 64),
        Code::Ldtclra32 => (1, 32),
        Code::Ldtclra64 => (1, 64),
        Code::Ldtclral32 => (1, 32),
        Code::Ldtclral64 => (1, 64),
        Code::Ldtset32 => (2, 32),
        Code::Ldtset64 => (2, 64),
        Code::Ldtsetl32 => (2, 32),
        Code::Ldtsetl64 => (2, 64),
        Code::Ldtseta32 => (2, 32),
        Code::Ldtseta64 => (2, 64),
        Code::Ldtsetal32 => (2, 32),
        Code::Ldtsetal64 => (2, 64),
        Code::Swpt32 => (3, 32),
        Code::Swpt64 => (3, 64),
        Code::Swptl32 => (3, 32),
        Code::Swptl64 => (3, 64),
        Code::Swpta32 => (3, 32),
        Code::Swpta64 => (3, 64),
        Code::Swptal32 => (3, 32),
        Code::Swptal64 => (3, 64),
        Code::Ldtxr32 => (6, 32),
        Code::Ldtxr64 => (6, 64),
        Code::Ldatxr32 => (6, 32),
        Code::Ldatxr64 => (6, 64),
        Code::Sttxr32 => (7, 32),
        Code::Sttxr64 => (7, 64),
        Code::Stltxr32 => (7, 32),
        Code::Stltxr64 => (7, 64),
        Code::Cast64 => (4, 64),
        Code::Casat64 => (4, 64),
        Code::Caslt64 => (4, 64),
        Code::Casalt64 => (4, 64),
        Code::Caspt64 => (5, 64),
        Code::Caspat64 => (5, 64),
        Code::Casplt64 => (5, 64),
        Code::Caspalt64 => (5, 64),
        _ => return None,
    };
    let w = insn.word();
    let load_barrier_read_excluded = match kind {
        0..=3 => w & 31 == 31,
        4 => w >> 16 & 31 == 31,
        _ => false,
    };
    let acquire = if kind == 6 {
        w & (1 << 15) != 0
    } else if kind == 7 {
        false
    } else {
        w & (1 << if kind < 4 { 23 } else { 22 }) != 0 && !load_barrier_read_excluded
    };
    let release = if kind == 7 {
        w & (1 << 15) != 0
    } else if kind == 6 {
        false
    } else {
        w & (1 << if kind < 4 { 22 } else { 15 }) != 0
    };
    Some(Form {
        kind,
        bits,
        acquire,
        release,
        load_barrier_read_excluded,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    Some(program(form(insn)?))
}
#[cfg(feature = "arm64")]
pub(crate) fn load_barrier_read_excluded(insn: &farm64::Instruction) -> bool {
    form(insn).is_some_and(|form| form.load_barrier_read_excluded)
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let mut out = Vec::new();
    for i in 0..insn.op_count() {
        let mut v = crate::arm64::decode::convert_operand(insn, i).ok()?;
        if let architectura_core::OperandView::Memory(ref mut m) = v {
            m.size_bits = f.bits * if f.kind == 5 { 2 } else { 1 };
        }
        out.push(v);
    }
    out.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    if f.kind == 7 {
        let architectura_core::OperandView::Memory(memory) = out.get(2)? else {
            return None;
        };
        out.push(architectura_core::OperandView::Register(memory.base?));
    }
    Some(out)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    let kind = match n {
        "LDTADD" => 0,
        "LDTCLR" => 1,
        "LDTSET" => 2,
        "SWPT" => 3,
        "CAST" => 4,
        "CASPT" => 5,
        "LDTXR" | "LDATXR" => 6,
        "STTXR" | "STLTXR" => 7,
        _ => return None,
    };
    Some(program(Form {
        kind,
        bits: 64,
        acquire: n == "LDATXR",
        release: n == "STLTXR",
        load_barrier_read_excluded: false,
    }))
}
fn program(f: Form) -> &'static SemProgram {
    crate::arm64::programs::memext_atomic_extra::program_for(route(
        f.kind, f.bits, f.acquire, f.release,
    ))
    .expect("every unprivileged atomic form has a generated route")
}
/// The generated route for an unprivileged atomic form: the base mnemonic with
/// its effective ordering suffix, plus the register width where it varies.
pub(crate) fn route(kind: u8, bits: u16, acquire: bool, release: bool) -> &'static str {
    const RMW: [[[&str; 4]; 2]; 4] = [
        [
            ["LDTADD.32", "LDTADDL.32", "LDTADDA.32", "LDTADDAL.32"],
            ["LDTADD.64", "LDTADDL.64", "LDTADDA.64", "LDTADDAL.64"],
        ],
        [
            ["LDTCLR.32", "LDTCLRL.32", "LDTCLRA.32", "LDTCLRAL.32"],
            ["LDTCLR.64", "LDTCLRL.64", "LDTCLRA.64", "LDTCLRAL.64"],
        ],
        [
            ["LDTSET.32", "LDTSETL.32", "LDTSETA.32", "LDTSETAL.32"],
            ["LDTSET.64", "LDTSETL.64", "LDTSETA.64", "LDTSETAL.64"],
        ],
        [
            ["SWPT.32", "SWPTL.32", "SWPTA.32", "SWPTAL.32"],
            ["SWPT.64", "SWPTL.64", "SWPTA.64", "SWPTAL.64"],
        ],
    ];
    let order = usize::from(acquire) * 2 + usize::from(release);
    let x = usize::from(bits == 64);
    match kind {
        0..=3 => RMW[usize::from(kind)][x][order],
        4 => ["CAST", "CASLT", "CASAT", "CASALT"][order],
        5 => ["CASPT", "CASPLT", "CASPAT", "CASPALT"][order],
        6 => [["LDTXR.32", "LDATXR.32"], ["LDTXR.64", "LDATXR.64"]][x][usize::from(acquire)],
        _ => [["STTXR.32", "STLTXR.32"], ["STTXR.64", "STLTXR.64"]][x][usize::from(release)],
    }
}

#[cfg(feature = "arm64")]
pub fn base_name(n: &str) -> Option<&'static str> {
    Some(match n {
        "LDTADD" => "LDTADD",
        "LDTADDL" => "LDTADD",
        "LDTADDA" => "LDTADD",
        "LDTADDAL" => "LDTADD",
        "LDTCLR" => "LDTCLR",
        "LDTCLRL" => "LDTCLR",
        "LDTCLRA" => "LDTCLR",
        "LDTCLRAL" => "LDTCLR",
        "LDTSET" => "LDTSET",
        "LDTSETL" => "LDTSET",
        "LDTSETA" => "LDTSET",
        "LDTSETAL" => "LDTSET",
        "SWPT" => "SWPT",
        "SWPTL" => "SWPT",
        "SWPTA" => "SWPT",
        "SWPTAL" => "SWPT",
        "LDTXR" => "LDTXR",
        "LDATXR" => "LDATXR",
        "STTXR" => "STTXR",
        "STLTXR" => "STLTXR",
        "CAST" => "CAST",
        "CASAT" => "CAST",
        "CASLT" => "CAST",
        "CASALT" => "CAST",
        "CASPT" => "CASPT",
        "CASPAT" => "CASPT",
        "CASPLT" => "CASPT",
        "CASPALT" => "CASPT",
        _ => return None,
    })
}
