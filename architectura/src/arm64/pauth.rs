//! Pointer authentication and authenticated transfers: route selection and
//! decoder operands. The semantics, including the QARMA integer graphs, are
//! `semantics/arm64/sysptr_pauth.asem`. Guest state supplies keys, exact
//! address-range masks and control policy; PACIMP remains an explicit
//! implementation-defined numerical primitive.
use crate::arm64::programs::sysptr_pauth as generated;
use architectura_core::SemProgram;

#[path = "pauth_context.rs"]
pub mod context;

#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    flow: u8,
    #[cfg(feature = "arm64")]
    implicit: bool,
    writeback: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let mut flow = 0;
    let mut implicit = false;
    let kind = match insn.code() {
        Code::Pacia
        | Code::Pacib
        | Code::Pacda
        | Code::Pacdb
        | Code::PaciaDp
        | Code::PacibDp
        | Code::PacdaDp
        | Code::PacdbDp
        | Code::PacizaDp
        | Code::PacizbDp
        | Code::PacdzaDp
        | Code::PacdzbDp => 0,
        Code::Autia
        | Code::Autib
        | Code::Autda
        | Code::Autdb
        | Code::AutiaDp
        | Code::AutibDp
        | Code::AutdaDp
        | Code::AutdbDp
        | Code::AutizaDp
        | Code::AutizbDp
        | Code::AutdzaDp
        | Code::AutdzbDp => 1,
        Code::Xpaci | Code::Xpacd | Code::XpaciDp | Code::XpacdDp => 2,
        Code::Pacga => 3,
        Code::Pacm => 4,
        Code::Eretaa | Code::Eretab => {
            flow = 5;
            implicit = true;
            1
        }
        Code::LdraaOff | Code::LdrabOff | Code::LdraaPre | Code::LdrabPre => {
            flow = 4;
            1
        }
        Code::Braa | Code::Braaz | Code::Brab | Code::Brabz => {
            flow = 1;
            1
        }
        Code::Blraa | Code::Blraaz | Code::Blrab | Code::Blrabz => {
            flow = 2;
            1
        }
        Code::Retaa
        | Code::Retab
        | Code::Retaasppc
        | Code::Retabsppc
        | Code::Retaasppcr
        | Code::Retabsppcr => {
            flow = 3;
            implicit = true;
            1
        }
        Code::Paciasppc | Code::Pacibsppc | Code::Pacnbiasppc | Code::Pacnbibsppc => {
            implicit = true;
            0
        }
        Code::Autiasppc | Code::Autibsppc | Code::Autiasppcr | Code::Autibsppcr => {
            implicit = true;
            1
        }
        Code::HintGeneric => {
            implicit = true;
            match insn.mnemonic().name() {
                "pacia1716" | "pacib1716" | "paciasp" | "pacibsp" | "paciaz" | "pacibz" => 0,
                "autia1716" | "autib1716" | "autiasp" | "autibsp" | "autiaz" | "autibz" => 1,
                "xpaclri" => 2,
                "pacm" => 4,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(Form {
        kind,
        flow,
        implicit,
        writeback: matches!(insn.code(), Code::LdraaPre | Code::LdrabPre),
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    generated::program_for(route(form(insn)?))
}
/// Select the guarded variants only for the corresponding validated native
/// form. The data PAC and BRA routes retain the original graph.
#[cfg(feature = "arm64")]
pub(crate) fn gcs_program(
    insn: &architectura_core::ValidatedInsn,
    mnemonic: &str,
) -> Result<Option<&'static SemProgram>, architectura_core::LiftError> {
    use architectura_core::{DecoderFailure, DecoderFailureKind, InsnView};

    let route = match mnemonic {
        "BLRAA" | "BLRAB" | "BLRAAZ" | "BLRABZ" => "BLRA.gcs",
        "RETAA" | "RETAB" | "RETAASPPC" | "RETABSPPC" | "RETAASPPCR" | "RETABSPPCR" => "RETA.gcs",
        "ERETAA" | "ERETAB" => "ERETA.gcs",
        _ => return Ok(None),
    };
    if !insn.aarch64_gcs_implemented() {
        return Ok(None);
    }
    let pc = insn.address();
    let invalid = || {
        DecoderFailure::new(DecoderFailureKind::InvalidEncoding, pc, insn.byte_len())
            .with_detail("guarded authenticated AArch64 branch disagrees with decoded operands")
    };
    if insn.byte_len() != 4 || insn.next_address() != pc.wrapping_add(4) {
        return Err(invalid().into());
    }
    let encoding = insn.encoding().ok_or_else(invalid)?;
    let mut decoder = farm64::Decoder::new(encoding.as_bytes(), pc, farm64::DecoderOptions::NONE);
    let native = decoder.decode();
    if !native.mnemonic().name().eq_ignore_ascii_case(mnemonic)
        || operands(&native).as_deref() != Some(insn.operands())
    {
        return Err(invalid().into());
    }
    Ok(generated::program_for(route))
}

#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let name = insn.mnemonic().name();
    if f.flow == 5 {
        return Some(vec![
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
            ),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
        ]);
    }
    if f.kind == 4 {
        return Some(vec![architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
        )]);
    }
    if f.flow == 4 {
        let mem = crate::arm64::decode::convert_operand(insn, 1).ok()?;
        let architectura_core::OperandView::Memory(m) = &mem else {
            return None;
        };
        let base = m.base?;
        return Some(vec![
            crate::arm64::decode::convert_operand(insn, 0).ok()?,
            architectura_core::OperandView::Register(base),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
            ),
            architectura_core::OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 64).ok()?,
            ),
            mem,
        ]);
    }

    let imm = |n, bits| {
        architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(n, bits).expect("PAC immediate"),
        )
    };
    let reg = |n| architectura_core::OperandView::Register(crate::arm64::regmap::gpr(n, 64));
    let cv = |i| crate::arm64::decode::convert_operand(insn, i).ok();
    let (pointer, modifier, extra) = if f.implicit {
        let ptr = reg(if name.ends_with("1716") { 17 } else { 30 });
        let modifier = if name.ends_with("1716") {
            reg(16)
        } else if name.contains("sp") || f.flow == 3 {
            reg(crate::arm64::regmap::SP)
        } else {
            imm(0, 64)
        };
        let extra = if name.ends_with("1716") {
            reg(15)
        } else if matches!(name, "autiasp" | "autibsp") {
            reg(16)
        } else if insn.op_count() > 0 {
            cv(0)?
        } else {
            imm(0, 64)
        };
        (ptr, modifier, extra)
    } else {
        (
            cv(if f.kind == 3 { 1 } else { 0 })?,
            if f.kind == 3 {
                cv(2)?
            } else if insn.op_count() > 1 {
                cv(1)?
            } else {
                imm(0, 64)
            },
            imm(0, 64),
        )
    };
    let mut out = if f.kind == 3 {
        vec![cv(0)?, pointer, modifier]
    } else {
        vec![pointer, modifier]
    };
    out.push(imm(insn.word().into(), 32));
    out.push(extra);
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let (kind, flow) = match name {
        "PACIA171615" | "PACIB171615" => return program_for_171615(false),
        "AUTIA171615" | "AUTIB171615" => return program_for_171615(true),
        "PACIA" | "PACIB" | "PACDA" | "PACDB" | "PACIZA" | "PACIZB" | "PACDZA" | "PACDZB"
        | "PACIA1716" | "PACIB1716" | "PACIASP" | "PACIBSP" | "PACIAZ" | "PACIBZ" | "PACIASPPC"
        | "PACIBSPPC" | "PACNBIASPPC" | "PACNBIBSPPC" => (0, 0),
        "AUTIA" | "AUTIB" | "AUTDA" | "AUTDB" | "AUTIZA" | "AUTIZB" | "AUTDZA" | "AUTDZB"
        | "AUTIA1716" | "AUTIB1716" | "AUTIASP" | "AUTIBSP" | "AUTIAZ" | "AUTIBZ" | "AUTIASPPC"
        | "AUTIBSPPC" | "AUTIASPPCR" | "AUTIBSPPCR" => (1, 0),
        "XPACI" | "XPACD" | "XPACLRI" => (2, 0),
        "PACGA" => (3, 0),
        "PACM" => (4, 0),
        "LDRAA" | "LDRAB" => (1, 4),
        "ERETAA" | "ERETAB" => (1, 5),
        "BRAA" | "BRAAZ" | "BRAB" | "BRABZ" => (1, 1),
        "BLRAA" | "BLRAAZ" | "BLRAB" | "BLRABZ" => (1, 2),
        "RETAA" | "RETAB" | "RETAASPPC" | "RETABSPPC" | "RETAASPPCR" | "RETABSPPCR" => (1, 3),
        _ => return None,
    };
    generated::program_for(route(Form {
        kind,
        flow,
        #[cfg(feature = "arm64")]
        implicit: false,
        writeback: false,
    }))
}
pub(crate) fn program_for_171615(authenticate: bool) -> Option<&'static SemProgram> {
    generated::program_for(if authenticate {
        "AUT.171615"
    } else {
        "PAC.171615"
    })
}
/// Kind: 0 PAC, 1 AUT, 2 XPAC, 3 PACGA, 4 PACM. Flow: 0 data, 1 branch,
/// 2 branch with link, 3 return, 4 load, 5 exception return.
fn route(f: Form) -> &'static str {
    match (f.kind, f.flow, f.writeback) {
        (4, ..) => "PACM",
        (0, ..) => "PAC",
        (2, ..) => "XPAC",
        (3, ..) => "PACGA",
        (_, 1, _) => "BRA",
        (_, 2, _) => "BLRA",
        (_, 3, _) => "RETA",
        (_, 4, false) => "LDRA",
        (_, 4, true) => "LDRA.pre",
        (_, 5, _) => "ERETA",
        _ => "AUT",
    }
}
