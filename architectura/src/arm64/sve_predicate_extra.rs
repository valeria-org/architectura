//! ADDSVL/ADDSPL, CTERM, PSEL, FIRSTP/LASTP and PMOV: route selection only;
//! the semantics are authored in `semantics/arm64/sve_pred_extra.asem`.
use architectura_core::SemProgram;

/// PMOV routes `[to vector][(1 << size) - 1 + index]`.
const PMOV_ROUTES: [[&str; 15]; 2] = [
    [
        "PMOV.p.b.0",
        "PMOV.p.h.0",
        "PMOV.p.h.1",
        "PMOV.p.s.0",
        "PMOV.p.s.1",
        "PMOV.p.s.2",
        "PMOV.p.s.3",
        "PMOV.p.d.0",
        "PMOV.p.d.1",
        "PMOV.p.d.2",
        "PMOV.p.d.3",
        "PMOV.p.d.4",
        "PMOV.p.d.5",
        "PMOV.p.d.6",
        "PMOV.p.d.7",
    ],
    [
        "PMOV.z.b.0",
        "PMOV.z.h.0",
        "PMOV.z.h.1",
        "PMOV.z.s.0",
        "PMOV.z.s.1",
        "PMOV.z.s.2",
        "PMOV.z.s.3",
        "PMOV.z.d.0",
        "PMOV.z.d.1",
        "PMOV.z.d.2",
        "PMOV.z.d.3",
        "PMOV.z.d.4",
        "PMOV.z.d.5",
        "PMOV.z.d.6",
        "PMOV.z.d.7",
    ],
];

/// PMOV direction, element bits and the vector part index.
#[cfg(feature = "arm64")]
fn pmov(insn: &farm64::Instruction) -> Option<(bool, u16, u8)> {
    let to_vector =
        matches!(insn.op(0),farm64::Operand::Reg {reg,..} if reg.class()==farm64::RegClass::Sve);
    let farm64::Operand::Reg { arr: Some(a), .. } = insn.op(usize::from(to_vector)) else {
        return None;
    };
    let index = match insn.op(usize::from(!to_vector)) {
        farm64::Operand::Reg { lane, .. } => lane.unwrap_or(0),
        _ => return None,
    };
    Some((to_vector, a.element_bits(), index))
}
#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SvePmov => {
            let (to_vector, bits, index) = pmov(insn)?;
            let elements = usize::from(bits / 8);
            if !elements.is_power_of_two() || usize::from(index) >= elements {
                return None;
            }
            PMOV_ROUTES[usize::from(to_vector)].get(elements - 1 + usize::from(index))?
        }
        Code::SveAddsvl => "ADDSVL",
        Code::SveAddspl => "ADDSPL",
        Code::SveCterm => {
            if insn.mnemonic().name() == "ctermne" {
                "CTERMNE"
            } else {
                "CTERMEQ"
            }
        }
        Code::SvePsel => "PSEL",
        Code::SveFirstp => "FIRSTP",
        Code::SveLastp => "LASTP",
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    match insn.code() {
        farm64::Code::SvePmov => pmov(insn).map(|(_, bits, _)| bits),
        farm64::Code::SvePsel | farm64::Code::SveFirstp | farm64::Code::SveLastp => {
            match insn.op(2) {
                farm64::Operand::IndexedElement { arr: Some(a), .. }
                | farm64::Operand::Reg { arr: Some(a), .. } => Some(a.element_bits()),
                _ => None,
            }
        }
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_extra::program_for(route(insn)?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let route = match name {
        "PMOV" => PMOV_ROUTES[0][0],
        "ADDSVL" | "ADDSPL" | "CTERMEQ" | "CTERMNE" | "PSEL" | "FIRSTP" | "LASTP" => name,
        _ => return None,
    };
    crate::arm64::programs::sve_pred_extra::program_for(route)
}
