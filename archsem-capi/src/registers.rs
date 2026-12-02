//! The register file of each machine architecture, enumerated.
//!
//! Every register view the lifter can name for an architecture gets one
//! entry: each access width of each banked register, x86 high-byte views,
//! and the registers the x86 manifest keeps outside its banks (x87, opmask,
//! tile, descriptor-table selectors). Each entry points at its storage parent:
//! the entry of the same `(bank, role, cid)` at offset 0 and the widest width.
//! Tables are built once per process and never freed.

use std::collections::HashMap;
use std::sync::OnceLock;

use architectura_core::{ArchManifest, Flag, RegisterDesc, RegisterId, RegisterRole};

use crate::abi;
use crate::lift::Isa;
use crate::view::{register, Strings};

/// `(bank, role, cid, offset, bits)`.
type Key = (u8, u8, u32, u16, u16);

pub(crate) struct RegisterTable {
    entries: Box<[abi::RegisterInfo]>,
    exact: HashMap<Key, usize>,
    /// `(bank, role, cid)` to the parent entry.
    parents: HashMap<(u8, u8, u32), usize>,
    names: HashMap<String, usize>,
    _strings: Strings,
}

// SAFETY: a table is immutable once built; its raw pointers point into its
// own `_strings`, which never moves or changes afterwards.
unsafe impl Send for RegisterTable {}
// SAFETY: as above.
unsafe impl Sync for RegisterTable {}

impl RegisterTable {
    pub(crate) fn of(isa: Isa) -> &'static Self {
        static TABLES: [OnceLock<RegisterTable>; 2] = [OnceLock::new(), OnceLock::new()];
        let slot = match isa {
            Isa::X86 => 0,
            Isa::Aarch64 => 1,
        };
        TABLES[slot].get_or_init(|| build(isa))
    }

    pub(crate) fn entries(&self) -> &[abi::RegisterInfo] {
        &self.entries
    }

    pub(crate) fn find(&self, reg: &abi::Register) -> Option<&abi::RegisterInfo> {
        self.exact
            .get(&(reg.bank, reg.role, reg.cid, reg.offset, reg.bits))
            .map(|&index| &self.entries[index])
    }

    pub(crate) fn parent(&self, reg: &abi::Register) -> Option<&abi::RegisterInfo> {
        self.parents
            .get(&(reg.bank, reg.role, reg.cid))
            .map(|&index| &self.entries[index])
    }

    pub(crate) fn by_name(&self, name: &str) -> Option<&abi::RegisterInfo> {
        self.names
            .get(&name.trim().to_ascii_lowercase())
            .map(|&index| &self.entries[index])
    }
}

fn role_code(role: RegisterRole) -> u8 {
    match role {
        RegisterRole::Physical => abi::REGISTER_ROLE_PHYSICAL,
        RegisterRole::Flag => abi::REGISTER_ROLE_FLAG,
        RegisterRole::System => abi::REGISTER_ROLE_SYSTEM,
        RegisterRole::ProgramCounter => abi::REGISTER_ROLE_PROGRAM_COUNTER,
        _ => abi::REGISTER_ROLE_OTHER,
    }
}

fn flag_code(flag: Flag) -> u32 {
    match flag {
        Flag::Zero => abi::CPU_FLAG_ZERO,
        Flag::Sign => abi::CPU_FLAG_SIGN,
        Flag::Carry => abi::CPU_FLAG_CARRY,
        Flag::Overflow => abi::CPU_FLAG_OVERFLOW,
        Flag::Parity => abi::CPU_FLAG_PARITY,
        Flag::AuxCarry => abi::CPU_FLAG_AUX_CARRY,
        #[allow(unreachable_patterns)]
        _ => abi::CPU_FLAG_OTHER,
    }
}

/// One storage cell: a `(bank, role, cid)` and every view of it.
struct Cell {
    bank: &'static str,
    id: RegisterId,
    /// Access widths at offset 0; the widest is the parent.
    widths: Vec<u16>,
    /// Further `(offset, bits)` views (x86 `AH`).
    slices: Vec<(u16, u16)>,
}

fn cells(isa: Isa, manifest: &ArchManifest) -> Vec<Cell> {
    let arch = manifest.register_file.stack_pointer.id.arch;
    let mut cells = Vec::new();
    for bank in manifest.register_file.banks {
        for n in 0..u32::from(bank.count) {
            let mut widths = bank.widths.to_vec();
            widths.sort_unstable();
            cells.push(Cell {
                bank: bank.name,
                id: RegisterId {
                    cid: bank.base_cid + n,
                    arch,
                    offset: 0,
                    role: bank.role,
                },
                widths,
                slices: Vec::new(),
            });
        }
    }
    let mut extra = |bank: &'static str, id: RegisterId, bits: u16| {
        cells.push(Cell {
            bank,
            id,
            widths: vec![bits],
            slices: Vec::new(),
        });
    };
    match isa {
        Isa::X86 => {
            use architectura::x86::regmap as r;
            for n in 0..8 {
                extra("x87", RegisterId::physical(r::ST_BASE + n, r::ARCH), 80);
            }
            extra("x87", RegisterId::physical(r::FPCW, r::ARCH), 16);
            extra("x87", RegisterId::physical(r::FPSW, r::ARCH), 16);
            // X87_TOP is banked (`x87-top`, widths 3 and 8).
            extra("x87", RegisterId::physical(r::FPTW, r::ARCH), 16);
            for n in 0..8 {
                extra("opmask", RegisterId::physical(r::K_BASE + n, r::ARCH), 64);
            }
            for n in 0..8 {
                extra("tile", RegisterId::physical(r::TMM_BASE + n, r::ARCH), 8192);
            }
            for n in 0..8 {
                extra("mmx", RegisterId::physical(r::MMX_BASE + n, r::ARCH), 64);
            }
            extra(
                "descriptor-tables",
                RegisterId::system(r::LDTR, r::ARCH),
                16,
            );
            extra("descriptor-tables", RegisterId::system(r::TR, r::ARCH), 16);
            // AH, CH, DH, BH.
            for cell in cells.iter_mut().filter(|cell| {
                cell.bank == "gpr" && cell.id.role == RegisterRole::Physical && cell.id.cid < 4
            }) {
                cell.slices.push((8, 8));
            }
        }
        Isa::Aarch64 => {
            use architectura::arm64::regmap as r;
            cells.push(Cell {
                bank: "zero",
                id: RegisterId::physical(r::XZR, r::ARCH),
                widths: vec![32, 64],
                slices: Vec::new(),
            });
        }
    }
    cells
}

fn build(isa: Isa) -> RegisterTable {
    let manifest: &'static ArchManifest = match isa {
        Isa::X86 => &architectura::x86::X86_MANIFEST,
        Isa::Aarch64 => &architectura::arm64::ARM64_MANIFEST,
    };
    let namer = isa.namer();
    let file = &manifest.register_file;
    let same_storage =
        |a: RegisterId, b: RegisterId| a.cid == b.cid && a.arch == b.arch && a.role == b.role;
    let mut strings = Strings::default();
    let mut entries = Vec::new();
    let mut exact = HashMap::new();
    let mut parents = HashMap::new();
    let mut names = HashMap::new();
    for cell in cells(isa, manifest) {
        let parent_bits = cell.widths.iter().copied().max().unwrap_or(1);
        let mut views: Vec<(u16, u16)> = cell.widths.iter().map(|&bits| (0, bits)).collect();
        views.extend(cell.slices.iter().copied());
        let parent_index = entries.len()
            + views
                .iter()
                .position(|&view| view == (0, parent_bits))
                .expect("the widest width is a view");
        let bank_name = strings.intern(cell.bank);
        let status_flag = manifest
            .flag_model
            .flags
            .iter()
            .find(|flag| same_storage(flag.reg.id, cell.id));
        let mut cell_flags = 0;
        if same_storage(file.stack_pointer.id, cell.id) {
            cell_flags |= abi::REGISTER_INFO_STACK_POINTER;
        }
        if file
            .link_register
            .is_some_and(|link| same_storage(link.id, cell.id))
        {
            cell_flags |= abi::REGISTER_INFO_LINK_REGISTER;
        }
        if file
            .zero_register
            .is_some_and(|zero| same_storage(zero, cell.id))
        {
            cell_flags |= abi::REGISTER_INFO_ZERO_REGISTER;
        }
        if cell.id.role == RegisterRole::ProgramCounter {
            cell_flags |= abi::REGISTER_INFO_PROGRAM_COUNTER;
        }
        let flag = match status_flag {
            Some(flag) => {
                cell_flags |= abi::REGISTER_INFO_STATUS_FLAG;
                flag_code(flag.flag)
            }
            None if isa == Isa::X86
                && cell.id.role == RegisterRole::Flag
                && cell.id.cid == architectura::x86::regmap::DF =>
            {
                abi::CPU_FLAG_DIRECTION
            }
            None if cell.id.role == RegisterRole::Flag => abi::CPU_FLAG_OTHER,
            None => abi::CPU_FLAG_NONE,
        };
        parents.insert(
            (cell.id.arch, role_code(cell.id.role), cell.id.cid),
            parent_index,
        );
        for (offset, bits) in views {
            let desc = RegisterDesc::new(RegisterId { offset, ..cell.id }, bits);
            let reg = register(namer, desc, &mut strings);
            let index = entries.len();
            exact.insert((reg.bank, reg.role, reg.cid, reg.offset, reg.bits), index);
            let is_parent = index == parent_index;
            // A name several widths share ("cr0") resolves to the parent.
            if is_parent {
                names.insert(namer(desc), index);
            } else {
                names.entry(namer(desc)).or_insert(index);
            }
            entries.push(abi::RegisterInfo {
                reg,
                parent: u32::try_from(parent_index).expect("register tables are small"),
                flags: cell_flags
                    | if is_parent {
                        abi::REGISTER_INFO_PARENT
                    } else {
                        0
                    },
                flag,
                reserved: 0,
                bank_name,
            });
        }
    }
    RegisterTable {
        entries: entries.into_boxed_slice(),
        exact,
        parents,
        names,
        _strings: strings,
    }
}

/// The table of an `ARCHSEM_ARCH_*`, if it is a machine architecture.
pub(crate) fn table(arch: u32) -> Option<&'static RegisterTable> {
    crate::lift::architecture(arch).map(|(isa, _, _)| RegisterTable::of(isa))
}

/// A pointer to `info`, or null.
pub(crate) fn pointer(info: Option<&abi::RegisterInfo>) -> *const abi::RegisterInfo {
    info.map_or(std::ptr::null(), |info| info as *const _)
}
