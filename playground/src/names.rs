use architectura_core::{RegisterDesc, RegisterRole};

/// Architecture family for human-readable register naming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchFamily {
    X86,
    Aarch64,
    Evm,
    Wasm,
}

/// Format a register descriptor into a human-readable architectural name.
pub fn register_name(family: ArchFamily, reg: RegisterDesc) -> String {
    let named = match family {
        ArchFamily::X86 => x86_name(reg),
        ArchFamily::Aarch64 => aarch64_name(reg),
        ArchFamily::Evm => evm_name(reg),
        ArchFamily::Wasm => wasm_name(reg),
    };
    named.unwrap_or_else(|| generic_name(reg))
}

fn generic_name(reg: RegisterDesc) -> String {
    let role = match reg.id.role {
        RegisterRole::Physical => "reg",
        RegisterRole::Flag => "flag",
        RegisterRole::System => "sys",
        RegisterRole::ProgramCounter => "pc",
        _ => "other",
    };
    if reg.id.offset == 0 {
        format!("{role}{}:{:#x}:{}", reg.id.arch, reg.id.cid, reg.bits)
    } else {
        format!(
            "{role}{}:{:#x}+{}:{}",
            reg.id.arch, reg.id.cid, reg.id.offset, reg.bits
        )
    }
}

fn x86_name(reg: RegisterDesc) -> Option<String> {
    use architectura::x86::regmap as r;

    if reg.id.arch != r::ARCH {
        return None;
    }
    let cid = reg.id.cid;
    let bits = reg.bits;
    let offset = reg.id.offset;
    match reg.id.role {
        RegisterRole::Flag => {
            const FLAGS: [&str; 7] = ["CF", "PF", "AF", "ZF", "SF", "OF", "DF"];
            (offset == 0 && (r::CF..=r::DF).contains(&cid))
                .then(|| FLAGS[(cid - r::CF) as usize].to_string())
        }
        RegisterRole::ProgramCounter if offset == 0 => match bits {
            64 => Some("RIP".into()),
            32 => Some("EIP".into()),
            16 => Some("IP".into()),
            _ => None,
        },
        RegisterRole::Physical if cid < 16 => {
            const LEGACY: [&str; 8] = ["AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI"];
            let n = cid as usize;
            match (bits, offset) {
                (8, 8) if n < 4 => Some(format!("{}H", &LEGACY[n][..1])),
                (_, 0) if n >= 8 => match bits {
                    64 => Some(format!("R{n}")),
                    32 => Some(format!("R{n}D")),
                    16 => Some(format!("R{n}W")),
                    8 => Some(format!("R{n}B")),
                    _ => None,
                },
                (64, 0) => Some(format!("R{}", LEGACY[n])),
                (32, 0) => Some(format!("E{}", LEGACY[n])),
                (16, 0) => Some(LEGACY[n].to_string()),
                (8, 0) if n < 4 => Some(format!("{}L", &LEGACY[n][..1])),
                (8, 0) => Some(format!("{}L", LEGACY[n])),
                _ => None,
            }
        }
        RegisterRole::Physical if offset == 0 => {
            let banked = |base: u32, count: u32, prefix: &str| {
                (cid >= base && cid < base + count).then(|| format!("{prefix}{}", cid - base))
            };
            if (r::VEC_BASE..r::VEC_BASE + 32).contains(&cid) {
                let prefix = match bits {
                    128 => "XMM",
                    256 => "YMM",
                    512 => "ZMM",
                    _ => return None,
                };
                return Some(format!("{prefix}{}", cid - r::VEC_BASE));
            }
            banked(r::K_BASE, 8, "K")
                .or_else(|| banked(r::TMM_BASE, 8, "TMM"))
                .or_else(|| banked(r::MMX_BASE, 8, "MM"))
                .or_else(|| banked(r::ST_BASE, 8, "ST"))
                .or_else(|| x87_control(cid))
        }
        RegisterRole::System if offset == 0 => {
            const SEGMENTS: [&str; 6] = ["ES", "CS", "SS", "DS", "FS", "GS"];
            match cid {
                r::MXCSR => Some("MXCSR".into()),
                r::RFLAGS_CONTROL => Some("RFLAGS.CONTROL".into()),
                r::FS_BASE => Some("FS.BASE".into()),
                r::GS_BASE => Some("GS.BASE".into()),
                r::KERNEL_GS_BASE => Some("KERNEL_GS.BASE".into()),
                r::SSP => Some("SSP".into()),
                r::SHSTK_ENABLED => Some("SHSTK.ENABLED".into()),
                r::LDTR => Some("LDTR".into()),
                r::TR => Some("TR".into()),
                _ if (r::CR_BASE..r::CR_BASE + 16).contains(&cid) => {
                    Some(format!("CR{}", cid - r::CR_BASE))
                }
                _ if (r::DR_BASE..r::DR_BASE + 16).contains(&cid) => {
                    Some(format!("DR{}", cid - r::DR_BASE))
                }
                _ if (r::SEG_BASE..r::SEG_BASE + 6).contains(&cid) => {
                    Some(SEGMENTS[(cid - r::SEG_BASE) as usize].into())
                }
                _ => x87_control(cid),
            }
        }
        _ => None,
    }
}

fn x87_control(cid: u32) -> Option<String> {
    use architectura::x86::regmap as r;
    match cid {
        r::FPCW => Some("FPCW".into()),
        r::FPSW => Some("FPSW".into()),
        r::X87_TOP => Some("FPTOP".into()),
        r::FPTW => Some("FPTW".into()),
        _ => None,
    }
}

fn aarch64_name(reg: RegisterDesc) -> Option<String> {
    use architectura::arm64::regmap as r;

    if reg.id.arch != r::ARCH || reg.id.offset != 0 {
        return None;
    }
    let cid = reg.id.cid;
    let bits = reg.bits;
    match reg.id.role {
        RegisterRole::Flag => match cid {
            r::N => Some("N".into()),
            r::Z => Some("Z".into()),
            r::C => Some("C".into()),
            r::V => Some("V".into()),
            _ => None,
        },
        RegisterRole::ProgramCounter => Some("PC".into()),
        RegisterRole::Physical => match (cid, bits) {
            (0..=30, 64) => Some(format!("X{cid}")),
            (0..=30, 32) => Some(format!("W{cid}")),
            (r::SP, 64) => Some("SP".into()),
            (r::SP, 32) => Some("WSP".into()),
            (r::XZR, 64) => Some("XZR".into()),
            (r::XZR, 32) => Some("WZR".into()),
            _ if bits == 256 && (r::PRED_BASE..r::PRED_BASE + 16).contains(&cid) => {
                Some(format!("P{}", cid - r::PRED_BASE))
            }
            _ if (r::VEC_BASE..r::VEC_BASE + 32).contains(&cid) => {
                let prefix = match bits {
                    8 => "B",
                    16 => "H",
                    32 => "S",
                    64 => "D",
                    128 => "Q",
                    2048 => "Z",
                    _ => return None,
                };
                Some(format!("{prefix}{}", cid - r::VEC_BASE))
            }
            _ => None,
        },
        RegisterRole::System => match cid {
            r::FPCR => Some("FPCR".into()),
            r::FPSR => Some("FPSR".into()),
            r::FPMR => Some("FPMR".into()),
            r::FFR if bits == 256 => Some("FFR".into()),
            r::ZT0 if bits == 512 => Some("ZT0".into()),
            r::STREAMING => Some("PSTATE.SM".into()),
            r::ZA_ENABLED => Some("PSTATE.ZA".into()),
            r::PACM => Some("PSTATE.PACM".into()),
            _ if (r::ZA_BASE..r::ZA_BASE + 256).contains(&cid) => {
                Some(format!("ZA.ROW{}", cid - r::ZA_BASE))
            }
            _ => None,
        },
        _ => None,
    }
}

fn evm_name(reg: RegisterDesc) -> Option<String> {
    const ENVIRONMENT: [&str; 14] = [
        "address",
        "origin",
        "caller",
        "callvalue",
        "calldatasize",
        "gasprice",
        "coinbase",
        "timestamp",
        "number",
        "prevrandao",
        "gaslimit",
        "chainid",
        "basefee",
        "blobbasefee",
    ];
    if reg.id == architectura::evm::EVM_SP.id {
        Some("sp".to_string())
    } else if reg.id == architectura::evm::EVM_MSIZE.id {
        Some("msize".to_string())
    } else if reg.id == architectura::evm::EVM_RETURNDATASIZE.id {
        Some("returndatasize".to_string())
    } else {
        architectura::evm::ENVIRONMENT_REGISTERS
            .iter()
            .position(|env| env.id == reg.id)
            .map(|index| ENVIRONMENT[index].to_string())
    }
}

fn wasm_name(reg: RegisterDesc) -> Option<String> {
    use architectura::wasm as w;
    let slot = |base: u32, prefix: &str| {
        (reg.id.cid >= base && reg.id.cid < base + 0x1000)
            .then(|| format!("{prefix}{}", reg.id.cid - base))
    };
    if reg.id.arch != w::WASM_LINK.id.arch || reg.id.offset != 0 {
        None
    } else if reg.id == w::WASM_LINK.id {
        Some("link".to_string())
    } else if reg.id == w::WASM_STACK_POINTER.id {
        Some("sp".to_string())
    } else {
        slot(w::STACK_REGISTER_BASE, "stack")
            .or_else(|| slot(w::LOCAL_REGISTER_BASE, "local"))
            .or_else(|| slot(w::GLOBAL_REGISTER_BASE, "global"))
    }
}
