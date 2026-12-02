//! The architectures the library lifts, with what each needs beyond its
//! manifest: register naming and name lookup.

use std::collections::HashMap;
use std::sync::OnceLock;

use architectura_core::{ArchManifest, RegisterDesc, RegisterId};

use crate::lift::Isa;
use crate::names::{cil_name, evm_name, lua_name, wasm_name, Namer};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Platform {
    X86,
    Aarch64,
    Evm,
    Cil,
    Wasm,
    Lua,
}

impl Platform {
    pub(crate) fn manifest(self) -> &'static ArchManifest {
        match self {
            Self::X86 => &architectura::x86::X86_MANIFEST,
            Self::Aarch64 => &architectura::arm64::ARM64_MANIFEST,
            Self::Evm => &architectura::evm::EVM_MANIFEST,
            Self::Cil => &architectura::cil::CIL_MANIFEST,
            Self::Wasm => &architectura::wasm::WASM_MANIFEST,
            Self::Lua => &architectura::lua::LUA_MANIFEST,
        }
    }

    pub(crate) fn namer(self) -> Namer {
        match self {
            Self::X86 => Isa::X86.namer(),
            Self::Aarch64 => Isa::Aarch64.namer(),
            Self::Evm => evm_name,
            Self::Cil => cil_name,
            Self::Wasm => wasm_name,
            Self::Lua => lua_name,
        }
    }

    /// The machine-code ISA, for platforms a lifter can decode.
    pub(crate) fn isa(self) -> Option<Isa> {
        match self {
            Self::X86 => Some(Isa::X86),
            Self::Aarch64 => Some(Isa::Aarch64),
            _ => None,
        }
    }

    pub(crate) fn of_isa(isa: Isa) -> Self {
        match isa {
            Isa::X86 => Self::X86,
            Isa::Aarch64 => Self::Aarch64,
        }
    }

    /// The platform whose manifest this is.
    pub(crate) fn of_manifest(manifest: &ArchManifest) -> Option<Self> {
        [
            Self::X86,
            Self::Aarch64,
            Self::Evm,
            Self::Cil,
            Self::Wasm,
            Self::Lua,
        ]
        .into_iter()
        .find(|platform| platform.manifest().id == manifest.id)
    }

    /// The register-identity bank byte of this platform's registers.
    fn register_arch(self) -> u8 {
        match self {
            Self::X86 => architectura::x86::regmap::ARCH,
            Self::Aarch64 => architectura::arm64::regmap::ARCH,
            Self::Evm => architectura::evm::EVM_SP.id.arch,
            Self::Cil => architectura::cil::CIL_STACK_POINTER.id.arch,
            Self::Wasm => architectura::wasm::WASM_LINK.id.arch,
            Self::Lua => architectura::lua::LUA_FRAME.id.arch,
        }
    }

    /// Resolve a register name, optionally with an access width
    /// (`"local0:32"`). A name that several widths share (a frontend's
    /// untyped slots) needs the width.
    pub(crate) fn register_by_name(self, name: &str) -> Result<RegisterDesc, String> {
        let lowered = name.trim().to_ascii_lowercase();
        let (base, bits) = match lowered.rsplit_once(':') {
            Some((base, bits)) if !bits.is_empty() && bits.bytes().all(|b| b.is_ascii_digit()) => {
                let bits = bits
                    .parse::<u16>()
                    .map_err(|_| format!("register width in {name:?} is out of range"))?;
                (base, Some(bits))
            }
            _ => (lowered.as_str(), None),
        };
        let candidates = self
            .names()
            .get(base)
            .ok_or_else(|| format!("unknown register {name:?}"))?;
        match bits {
            Some(bits) => candidates
                .iter()
                .find(|desc| desc.bits == bits)
                .copied()
                .ok_or_else(|| {
                    format!(
                        "{base} has no {bits}-bit access (widths: {})",
                        widths(candidates)
                    )
                }),
            None if candidates.len() == 1 => Ok(candidates[0]),
            None => Err(format!(
                "{base} has several widths ({}); name one, e.g. \"{base}:{}\"",
                widths(candidates),
                candidates[0].bits
            )),
        }
    }

    fn names(self) -> &'static HashMap<String, Vec<RegisterDesc>> {
        static TABLES: [OnceLock<HashMap<String, Vec<RegisterDesc>>>; 6] =
            [const { OnceLock::new() }; 6];
        TABLES[self as usize].get_or_init(|| self.name_table())
    }

    fn name_table(self) -> HashMap<String, Vec<RegisterDesc>> {
        let arch = self.register_arch();
        let namer = self.namer();
        let mut table: HashMap<String, Vec<RegisterDesc>> = HashMap::new();
        for bank in self.manifest().register_file.banks {
            for n in 0..u32::from(bank.count) {
                for &bits in bank.widths {
                    let desc = RegisterDesc::new(
                        RegisterId {
                            cid: bank.base_cid + n,
                            arch,
                            offset: 0,
                            role: bank.role,
                        },
                        bits,
                    );
                    let entry = table.entry(namer(desc)).or_default();
                    if !entry.contains(&desc) {
                        entry.push(desc);
                    }
                }
            }
        }
        // Registers outside the banks, or whose architectural width is fixed
        // although their bank lists several: the exact descriptor replaces
        // the bank-derived candidates for the name.
        let mut exact = |desc: RegisterDesc| {
            table.insert(namer(desc), vec![desc]);
        };
        match self {
            Self::X86 => {
                use architectura::x86::regmap as r;
                for cid in 0..4 {
                    exact(RegisterDesc::new(
                        RegisterId::physical(cid, r::ARCH).at_offset(8),
                        8,
                    ));
                }
                for n in 0..8 {
                    exact(r::gpr(r::K_BASE + n, 64));
                }
            }
            Self::Aarch64 => {
                use architectura::arm64::regmap as r;
                exact(r::gpr(r::XZR, 64));
                exact(r::gpr(r::XZR, 32));
            }
            Self::Evm => {
                use architectura::evm as e;
                for desc in [e::EVM_SP, e::EVM_MSIZE, e::EVM_RETURNDATASIZE]
                    .into_iter()
                    .chain(e::ENVIRONMENT_REGISTERS)
                {
                    exact(desc);
                }
            }
            Self::Cil => {
                use architectura::cil as c;
                for desc in [
                    c::CIL_STACK_POINTER,
                    c::CIL_EXCEPTION,
                    c::CIL_RET,
                    c::CIL_FILTER,
                ] {
                    exact(desc);
                }
            }
            Self::Wasm => {
                exact(architectura::wasm::WASM_LINK);
                exact(architectura::wasm::WASM_STACK_POINTER);
            }
            Self::Lua => {
                exact(architectura::lua::LUA_FRAME);
                exact(architectura::lua::LUA_LINK);
                exact(architectura::lua::LUA_LIMIT_TEMP);
                exact(architectura::lua::LUA_MOD_TEMP);
                exact(architectura::lua::LUA_POWER_TEMP);
                exact(architectura::lua::LUA_COMPARE_TEMP);
                exact(architectura::lua::LUA_COMPARE_ROUND);
            }
        }
        for candidates in table.values_mut() {
            candidates.sort_by_key(|desc| desc.bits);
        }
        table
    }
}

fn widths(candidates: &[RegisterDesc]) -> String {
    candidates
        .iter()
        .map(|desc| desc.bits.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_resolve_with_optional_widths() {
        assert_eq!(
            Platform::X86.register_by_name("RAX").unwrap(),
            architectura::x86::regmap::gpr(architectura::x86::regmap::RAX, 64)
        );
        assert_eq!(Platform::X86.register_by_name("rax:64").unwrap().bits, 64);
        assert!(Platform::X86.register_by_name("rax:32").is_err());
        assert_eq!(
            Platform::Evm.register_by_name("caller").unwrap(),
            architectura::evm::EVM_CALLER
        );
        let error = Platform::Wasm.register_by_name("local0").unwrap_err();
        assert!(error.contains("local0:"), "{error}");
        assert_eq!(
            Platform::Wasm.register_by_name("local0:32").unwrap().bits,
            32
        );
        assert_eq!(Platform::Cil.register_by_name("arg1:64").unwrap().bits, 64);
        assert_eq!(
            Platform::of_manifest(&architectura::wasm::WASM_MANIFEST),
            Some(Platform::Wasm)
        );
    }
}
