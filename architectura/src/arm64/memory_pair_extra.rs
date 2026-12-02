//! Unprivileged THE/LSUI and LSCP register-pair transfers: decoded-form
//! selection and operand plumbing. The pair event, independent GPR/V commits
//! and writeback are authored in `semantics/arm64/memext_memory_pair_extra.asem`.
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    load: bool,
    bits: u16,
    lscp: u8,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (load, bits) = match insn.code() {
        Code::LdtpPost | Code::LdtpOff | Code::LdtpPre | Code::Ldtnp => (true, 64),
        Code::SttpPost | Code::SttpOff | Code::SttpPre | Code::Sttnp => (false, 64),
        Code::LdtpqPost | Code::LdtpqOff | Code::LdtpqPre | Code::Ldtnpq => (true, 128),
        Code::SttpqPost | Code::SttpqOff | Code::SttpqPre | Code::Sttnpq => (false, 128),
        Code::LdapPair | Code::LdappPair | Code::StlpPair => {
            let load = insn.code() != Code::StlpPair;
            // Published Decode uses AND: either XZR suppresses acquire.
            let acquire = insn.word() & 31 != 31 && (insn.word() >> 16) & 31 != 31;
            return Some(Form {
                load,
                bits: 64,
                lscp: if !load {
                    3
                } else if !acquire {
                    4
                } else if insn.code() == Code::LdapPair {
                    1
                } else {
                    2
                },
            });
        }
        _ => return None,
    };
    Some(Form {
        load,
        bits,
        lscp: 0,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let p = program(f);
    if f.bits == 128 {
        let v = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
        Some(
            crate::arm64::programs::neon_vector_state::vector_overlap(
                p,
                &v,
                insn.mnemonic().name(),
            )
            .unwrap_or(p),
        )
    } else {
        Some(p)
    }
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let mut o = Vec::new();
    for i in 0..3 {
        let mut v = crate::arm64::decode::convert_operand(insn, i).ok()?;
        if let architectura_core::OperandView::Memory(ref mut m) = v {
            m.size_bits = 2 * f.bits;
        }
        o.push(v);
    }
    let architectura_core::OperandView::Memory(m) = &o[2] else {
        return None;
    };
    let base = m.base?;
    o.push(architectura_core::OperandView::Register(base));
    o.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(o)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    if matches!(n, "LDAP" | "LDAPP" | "STLP") {
        return Some(program(Form {
            load: n != "STLP",
            bits: 64,
            lscp: match n {
                "LDAP" => 1,
                "LDAPP" => 2,
                _ => 3,
            },
        }));
    }
    Some(program(Form {
        lscp: 0,
        load: match n {
            "LDTP" | "LDTNP" => true,
            "STTP" | "STTNP" => false,
            _ => return None,
        },
        bits: 64,
    }))
}
fn program(f: Form) -> &'static SemProgram {
    crate::arm64::programs::memext_memory_pair_extra::program_for(route(f.load, f.bits, f.lscp))
        .expect("every unprivileged/LSCP pair form has a generated route")
}
/// The generated route for a pair form. `lscp` is 0 for THE/LSUI pairs, else
/// 1 LDAP, 2 LDAPP, 3 STLP, 4 an LSCP load whose acquire was dropped.
pub(crate) fn route(load: bool, bits: u16, lscp: u8) -> &'static str {
    match (lscp, load, bits) {
        (0, true, 64) => "UNPRIV_PAIR_LOAD_X",
        (0, false, 64) => "UNPRIV_PAIR_STORE_X",
        (0, true, _) => "UNPRIV_PAIR_LOAD_Q",
        (0, false, _) => "UNPRIV_PAIR_STORE_Q",
        (1, ..) => "LDAP_PAIR",
        (2, ..) => "LDAPP_PAIR",
        (3, ..) => "STLP_PAIR",
        _ => "LSCP_PAIR_RELAXED",
    }
}
