//! Conventional assembly names for neutral register identities.
//!
//! Names are a presentation convenience only: consumers that key state by
//! register must use the structural `(bank, role, cid, offset, bits)` identity,
//! which is exact. A register this table does not know gets a generic,
//! still-unique spelling rather than a guess.

use architectura_core::{RegisterDesc, RegisterRole};

use crate::lift::Isa;

/// Renders a register descriptor for display.
pub(crate) type Namer = fn(RegisterDesc) -> String;

impl Isa {
    pub(crate) fn namer(self) -> Namer {
        match self {
            Isa::X86 => |reg| x86(reg).unwrap_or_else(|| generic(reg)),
            Isa::Aarch64 => |reg| aarch64(reg).unwrap_or_else(|| generic(reg)),
        }
    }
}

/// EVM: the runtime registers and the block/transaction environment.
pub(crate) fn evm_name(reg: RegisterDesc) -> String {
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
    let named = if reg.id == architectura::evm::EVM_SP.id {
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
    };
    named.unwrap_or_else(|| generic(reg))
}

/// CIL: the runtime registers and the evaluation-stack/argument/local slots.
pub(crate) fn cil_name(reg: RegisterDesc) -> String {
    use architectura::cil as c;
    let slot = |base: u32, prefix: &str| {
        (reg.id.cid >= base && reg.id.cid < base + u32::from(c::SLOT_REGISTER_COUNT))
            .then(|| format!("{prefix}{}", reg.id.cid - base))
    };
    let named = if reg.id.arch != c::CIL_STACK_POINTER.id.arch || reg.id.offset != 0 {
        None
    } else if reg.id == c::CIL_STACK_POINTER.id {
        Some("sp".to_string())
    } else if reg.id == c::CIL_EXCEPTION.id {
        Some("exception".to_string())
    } else if reg.id == c::CIL_RET.id {
        Some("ret".to_string())
    } else if reg.id == c::CIL_FILTER.id {
        Some("filter".to_string())
    } else {
        slot(c::STACK_REGISTER_BASE, "stack")
            .or_else(|| slot(c::ARG_REGISTER_BASE, "arg"))
            .or_else(|| slot(c::LOCAL_REGISTER_BASE, "loc"))
    };
    named.unwrap_or_else(|| generic(reg))
}

fn generic(reg: RegisterDesc) -> String {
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

fn x86(reg: RegisterDesc) -> Option<String> {
    use architectura::x86::regmap as r;

    if reg.id.arch != r::ARCH {
        return None;
    }
    let cid = reg.id.cid;
    let bits = reg.bits;
    let offset = reg.id.offset;
    match reg.id.role {
        RegisterRole::Flag => {
            const FLAGS: [&str; 7] = ["cf", "pf", "af", "zf", "sf", "of", "df"];
            (offset == 0 && (r::CF..=r::DF).contains(&cid))
                .then(|| FLAGS[(cid - r::CF) as usize].to_string())
        }
        RegisterRole::Physical if cid < u32::from(r::GPR_COUNT) => {
            const LEGACY: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
            let n = cid as usize;
            match (bits, offset) {
                (8, 8) if n < 4 => Some(format!("{}h", &LEGACY[n][..1])),
                (_, 0) if n >= 8 => match bits {
                    64 => Some(format!("r{n}")),
                    32 => Some(format!("r{n}d")),
                    16 => Some(format!("r{n}w")),
                    8 => Some(format!("r{n}b")),
                    _ => None,
                },
                (64, 0) => Some(format!("r{}", LEGACY[n])),
                (32, 0) => Some(format!("e{}", LEGACY[n])),
                (16, 0) => Some(LEGACY[n].to_string()),
                (8, 0) if n < 4 => Some(format!("{}l", &LEGACY[n][..1])),
                (8, 0) => Some(format!("{}l", LEGACY[n])),
                _ => None,
            }
        }
        RegisterRole::Physical if offset == 0 => {
            let banked = |base: u32, count: u32, prefix: &str| {
                (cid >= base && cid < base + count).then(|| format!("{prefix}{}", cid - base))
            };
            if (r::VEC_BASE..r::VEC_BASE + 32).contains(&cid) {
                let prefix = match bits {
                    128 => "xmm",
                    256 => "ymm",
                    512 => "zmm",
                    _ => return None,
                };
                return Some(format!("{prefix}{}", cid - r::VEC_BASE));
            }
            banked(r::K_BASE, 8, "k")
                .or_else(|| banked(r::TMM_BASE, 8, "tmm"))
                .or_else(|| banked(r::MMX_BASE, 8, "mm"))
                .or_else(|| banked(r::ST_BASE, 8, "st"))
                .or_else(|| x87_control(cid))
        }
        RegisterRole::System if offset == 0 => {
            const SEGMENTS: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];
            match cid {
                r::MXCSR => Some("mxcsr".into()),
                r::RFLAGS_CONTROL => Some("rflags.control".into()),
                r::FS_BASE => Some("fs.base".into()),
                r::GS_BASE => Some("gs.base".into()),
                r::KERNEL_GS_BASE => Some("kernel_gs.base".into()),
                r::SSP => Some("ssp".into()),
                r::SHSTK_ENABLED => Some("shstk.enabled".into()),
                r::LDTR => Some("ldtr".into()),
                r::TR => Some("tr".into()),
                _ if (r::CR_BASE..r::CR_BASE + 16).contains(&cid) => {
                    Some(format!("cr{}", cid - r::CR_BASE))
                }
                _ if (r::DR_BASE..r::DR_BASE + 16).contains(&cid) => {
                    Some(format!("dr{}", cid - r::DR_BASE))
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
        r::FPCW => Some("fpcw".into()),
        r::FPSW => Some("fpsw".into()),
        r::X87_TOP => Some("fptop".into()),
        r::FPTW => Some("fptw".into()),
        _ => None,
    }
}

fn aarch64(reg: RegisterDesc) -> Option<String> {
    use architectura::arm64::regmap as r;

    if reg.id.arch != r::ARCH || reg.id.offset != 0 {
        return None;
    }
    let cid = reg.id.cid;
    let bits = reg.bits;
    match reg.id.role {
        RegisterRole::Flag => match cid {
            r::N => Some("n".into()),
            r::Z => Some("z".into()),
            r::C => Some("c".into()),
            r::V => Some("v".into()),
            _ => None,
        },
        RegisterRole::Physical => match (cid, bits) {
            (0..=30, 64) => Some(format!("x{cid}")),
            (0..=30, 32) => Some(format!("w{cid}")),
            (r::SP, 64) => Some("sp".into()),
            (r::SP, 32) => Some("wsp".into()),
            (r::XZR, 64) => Some("xzr".into()),
            (r::XZR, 32) => Some("wzr".into()),
            _ if bits == 256 && (r::PRED_BASE..r::PRED_BASE + 16).contains(&cid) => {
                Some(format!("p{}", cid - r::PRED_BASE))
            }
            _ if (r::VEC_BASE..r::VEC_BASE + 32).contains(&cid) => {
                let prefix = match bits {
                    8 => "b",
                    16 => "h",
                    32 => "s",
                    64 => "d",
                    128 => "q",
                    2048 => "z",
                    _ => return None,
                };
                Some(format!("{prefix}{}", cid - r::VEC_BASE))
            }
            _ => None,
        },
        RegisterRole::System => match cid {
            r::FPCR => Some("fpcr".into()),
            r::FPSR => Some("fpsr".into()),
            r::FPMR => Some("fpmr".into()),
            r::FFR if bits == 256 => Some("ffr".into()),
            r::ZT0 if bits == 512 => Some("zt0".into()),
            r::STREAMING => Some("pstate.sm".into()),
            r::ZA_ENABLED => Some("pstate.za".into()),
            r::PACM => Some("pstate.pacm".into()),
            _ if (r::ZA_BASE..r::ZA_BASE + 256).contains(&cid) => {
                Some(format!("za.row{}", cid - r::ZA_BASE))
            }
            _ => None,
        },
        _ => None,
    }
}

/// WebAssembly: operand-stack slots, locals (parameters first), globals.
pub(crate) fn wasm_name(reg: RegisterDesc) -> String {
    use architectura::wasm as w;
    let slot = |base: u32, prefix: &str| {
        (reg.id.cid >= base && reg.id.cid < base + 0x1000)
            .then(|| format!("{prefix}{}", reg.id.cid - base))
    };
    let named = if reg.id.arch != w::WASM_LINK.id.arch || reg.id.offset != 0 {
        None
    } else if reg.id == w::WASM_LINK.id {
        Some("link".to_string())
    } else if reg.id == w::WASM_STACK_POINTER.id {
        Some("sp".to_string())
    } else {
        slot(w::STACK_REGISTER_BASE, "stack")
            .or_else(|| slot(w::LOCAL_REGISTER_BASE, "local"))
            .or_else(|| slot(w::GLOBAL_REGISTER_BASE, "global"))
    };
    named.unwrap_or_else(|| generic(reg))
}

/// Lua's activation and compiler-owned helper registers. Guest slots are memory.
pub(crate) fn lua_name(reg: RegisterDesc) -> String {
    if reg.id == architectura::lua::LUA_FRAME.id {
        "frame".to_string()
    } else if reg.id == architectura::lua::LUA_LINK.id {
        "link".to_string()
    } else if reg.id == architectura::lua::LUA_LIMIT_TEMP.id {
        "loop_limit".to_string()
    } else if reg.id == architectura::lua::LUA_MOD_TEMP.id {
        "modulo".to_string()
    } else if reg.id == architectura::lua::LUA_POWER_TEMP.id {
        "power".to_string()
    } else if reg.id == architectura::lua::LUA_COMPARE_TEMP.id {
        "compare".to_string()
    } else if reg.id == architectura::lua::LUA_COMPARE_ROUND.id {
        "compare_round".to_string()
    } else {
        generic(reg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_names_follow_intel_spelling() {
        use architectura::x86::regmap as r;
        let name = |reg| (Isa::X86.namer())(reg);
        assert_eq!(name(r::gpr(r::RAX, 64)), "rax");
        assert_eq!(name(r::gpr(r::RAX, 32)), "eax");
        assert_eq!(name(r::gpr(r::RAX, 8)), "al");
        assert_eq!(
            name(RegisterDesc::new(
                architectura_core::RegisterId::physical(r::RBX, r::ARCH).at_offset(8),
                8
            )),
            "bh"
        );
        assert_eq!(name(r::gpr(r::RSI, 8)), "sil");
        assert_eq!(name(r::gpr(9, 32)), "r9d");
        assert_eq!(name(r::gpr(r::VEC_BASE + 3, 256)), "ymm3");
        assert_eq!(name(r::flag(r::ZF)), "zf");
        assert_eq!(name(r::system(r::GS_BASE, 64)), "gs.base");
    }

    #[test]
    fn aarch64_names_and_generic_fallback() {
        use architectura::arm64::regmap as r;
        let name = |reg| (Isa::Aarch64.namer())(reg);
        assert_eq!(name(r::gpr(3, 64)), "x3");
        assert_eq!(name(r::gpr(3, 32)), "w3");
        assert_eq!(name(r::REG_SP), "sp");
        assert_eq!(name(r::flag(r::C)), "c");
        assert_eq!(name(r::gpr(r::VEC_BASE + 1, 128)), "q1");
        assert_eq!(name(r::predicate(15)), "p15");
        assert_eq!(name(r::REG_FFR), "ffr");
        assert_eq!(name(r::system(0x4321, 64)), "sys1:0x4321:64");
    }
}
