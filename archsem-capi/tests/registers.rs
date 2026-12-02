//! Register-file enumeration: the table, parent mapping, identification of
//! special registers, and coverage of every register lifted code names.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

fn table(arch: u32) -> &'static [abi::RegisterInfo] {
    let mut count = 0;
    let data = unsafe { archsem_arch_registers(arch, &mut count) };
    assert!(count > 0 && !data.is_null());
    unsafe { std::slice::from_raw_parts(data, count) }
}

fn text(pointer: *const std::ffi::c_char) -> String {
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn named(arch: u32, name: &str) -> &'static abi::RegisterInfo {
    let name = CString::new(name).unwrap();
    let found = unsafe { archsem_arch_find_register_by_name(arch, name.as_ptr()) };
    assert!(!found.is_null(), "{name:?}");
    unsafe { &*found }
}

fn parent_of(arch: u32, info: &abi::RegisterInfo) -> &'static abi::RegisterInfo {
    &table(arch)[info.parent as usize]
}

#[test]
fn x86_views_share_their_parent() {
    let arch = abi::ARCH_X86_64;
    let rax = named(arch, "rax");
    assert_ne!(rax.flags & abi::REGISTER_INFO_PARENT, 0);
    assert_eq!((rax.reg.cid, rax.reg.offset, rax.reg.bits), (0, 0, 64));
    for (name, offset, bits) in [("al", 0, 8), ("ah", 8, 8), ("ax", 0, 16), ("eax", 0, 32)] {
        let view = named(arch, name);
        assert_eq!(text(view.reg.name), name);
        assert_eq!((view.reg.offset, view.reg.bits), (offset, bits), "{name}");
        assert_eq!(view.reg.cid, rax.reg.cid);
        assert_eq!(view.flags & abi::REGISTER_INFO_PARENT, 0, "{name}");
        assert_eq!(text(parent_of(arch, view).reg.name), "rax", "{name}");
        // The parent of any slice of the same storage, listed or not.
        let parent = unsafe { archsem_arch_register_parent(arch, &view.reg) };
        assert!(ptr::eq(parent, rax));
        let exact = unsafe { archsem_arch_find_register(arch, &view.reg) };
        assert!(ptr::eq(exact, view));
    }
    assert_eq!(text(named(arch, "bh").reg.name), "bh");
    assert_eq!(text(parent_of(arch, named(arch, "r9d")).reg.name), "r9");
    assert_eq!(text(parent_of(arch, named(arch, "xmm3")).reg.name), "zmm3");
    assert_eq!(parent_of(arch, named(arch, "ymm3")).reg.bits, 512);
    assert_eq!(text(named(arch, "k1").bank_name), "opmask");
    assert_eq!(named(arch, "st0").reg.bits, 80);

    let rsp = named(arch, "rsp");
    assert_ne!(rsp.flags & abi::REGISTER_INFO_STACK_POINTER, 0);
    assert_ne!(
        named(arch, "esp").flags & abi::REGISTER_INFO_STACK_POINTER,
        0
    );
    assert_eq!(rax.flags & abi::REGISTER_INFO_STACK_POINTER, 0);

    let zf = named(arch, "zf");
    assert_eq!(zf.reg.role, abi::REGISTER_ROLE_FLAG);
    assert_eq!(zf.flag, abi::CPU_FLAG_ZERO);
    assert_ne!(zf.flags & abi::REGISTER_INFO_STATUS_FLAG, 0);
    assert_ne!(zf.flags & abi::REGISTER_INFO_PARENT, 0);
    // DF is a control flag, not a status flag; ZF shares RSP's cid, not its role.
    let df = named(arch, "df");
    assert_eq!(df.flag, abi::CPU_FLAG_DIRECTION);
    assert_eq!(df.flags & abi::REGISTER_INFO_STATUS_FLAG, 0);
    assert_eq!(zf.reg.cid, rsp.reg.cid);
    assert!(!ptr::eq(parent_of(arch, zf), rsp));
    let status: BTreeSet<_> = table(arch)
        .iter()
        .filter(|info| info.flags & abi::REGISTER_INFO_STATUS_FLAG != 0)
        .map(|info| text(info.reg.name))
        .collect();
    assert_eq!(
        status,
        ["af", "cf", "of", "pf", "sf", "zf"]
            .map(String::from)
            .into_iter()
            .collect()
    );
    // No machine register is the program counter on x86 or AArch64.
    assert!(table(arch)
        .iter()
        .all(|info| info.flags & abi::REGISTER_INFO_PROGRAM_COUNTER == 0));
}

#[test]
fn aarch64_views_share_their_parent() {
    let arch = abi::ARCH_AARCH64;
    let x0 = named(arch, "x0");
    let w0 = named(arch, "w0");
    assert_eq!(
        (w0.reg.cid, w0.reg.offset, w0.reg.bits),
        (x0.reg.cid, 0, 32)
    );
    assert!(ptr::eq(parent_of(arch, w0), x0));
    assert!(ptr::eq(parent_of(arch, x0), x0));
    // The SIMD&FP views are the low bits of the SVE vector: the widest cell
    // at offset 0 is `z1`, which therefore parents `q1` as well.
    for name in ["b1", "h1", "s1", "d1", "q1"] {
        let view = named(arch, name);
        assert_eq!(text(parent_of(arch, view).reg.name), "z1", "{name}");
    }
    assert_ne!(
        named(arch, "sp").flags & abi::REGISTER_INFO_STACK_POINTER,
        0
    );
    assert_ne!(
        named(arch, "x30").flags & abi::REGISTER_INFO_LINK_REGISTER,
        0
    );
    assert_ne!(
        named(arch, "xzr").flags & abi::REGISTER_INFO_ZERO_REGISTER,
        0
    );
    let flags: BTreeMap<_, _> = ["n", "z", "c", "v"]
        .into_iter()
        .map(|name| (name, named(arch, name).flag))
        .collect();
    assert_eq!(flags["n"], abi::CPU_FLAG_SIGN);
    assert_eq!(flags["z"], abi::CPU_FLAG_ZERO);
    assert_eq!(flags["c"], abi::CPU_FLAG_CARRY);
    assert_eq!(flags["v"], abi::CPU_FLAG_OVERFLOW);
    assert_eq!(text(named(arch, "fpcr").bank_name), "fpstate");
}

#[test]
fn tables_are_consistent() {
    for arch in [abi::ARCH_X86_64, abi::ARCH_X86_32, abi::ARCH_AARCH64] {
        let entries = table(arch);
        let mut parents = BTreeSet::new();
        for (index, info) in entries.iter().enumerate() {
            let parent = &entries[info.parent as usize];
            assert_ne!(parent.flags & abi::REGISTER_INFO_PARENT, 0);
            assert_eq!(
                (
                    parent.reg.bank,
                    parent.reg.role,
                    parent.reg.cid,
                    parent.reg.offset
                ),
                (info.reg.bank, info.reg.role, info.reg.cid, 0)
            );
            assert!(parent.reg.bits >= info.reg.offset + info.reg.bits);
            if info.flags & abi::REGISTER_INFO_PARENT != 0 {
                assert_eq!(info.parent as usize, index);
                assert!(parents.insert((info.reg.bank, info.reg.role, info.reg.cid)));
            }
            assert!(!text(info.reg.name).is_empty());
            assert!(ptr::eq(
                unsafe { archsem_arch_find_register(arch, &info.reg) },
                info
            ));
        }
    }
    let mut count = 7;
    assert!(unsafe { archsem_arch_registers(99, &mut count) }.is_null());
    assert_eq!(count, 0);
    assert!(unsafe { archsem_arch_find_register(abi::ARCH_X86_64, ptr::null()) }.is_null());
    assert!(unsafe { archsem_arch_find_register_by_name(abi::ARCH_X86_64, ptr::null()) }.is_null());
}

/// A deterministic xorshift generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Lifter(*mut LifterHandle);

impl Drop for Lifter {
    fn drop(&mut self) {
        unsafe { archsem_lifter_free(self.0) }
    }
}

/// Lift `samples` instruction encodings and check every register a node names
/// against the table. Returns how many instructions lifted.
fn sweep(arch: u32, samples: usize, mut encode: impl FnMut(&mut Rng) -> Vec<u8>) -> usize {
    let mut raw = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lifter_new(arch, 0, &mut raw, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let lifter = Lifter(raw);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut lifted = 0;
    let mut missing = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for _ in 0..samples {
        let bytes = encode(&mut rng);
        let mut fragment = ptr::null_mut();
        let status = unsafe {
            archsem_lift_instruction(
                lifter.0,
                bytes.as_ptr(),
                bytes.len(),
                0x40_0000,
                &mut fragment,
                ptr::null_mut(),
            )
        };
        if status != abi::STATUS_OK {
            continue;
        }
        lifted += 1;
        let mut count = 0;
        let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
        let nodes = if count == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(nodes, count) }
        };
        for node in nodes {
            if !matches!(
                node.kind,
                abi::NODE_READ_REG
                    | abi::NODE_WRITE_REG
                    | abi::NODE_INDEXED_REGISTER_READ
                    | abi::NODE_INDEXED_REGISTER_WRITE
            ) {
                continue;
            }
            let reg = &node.reg;
            seen.insert((reg.role, reg.cid));
            // Every register maps to a parent; a slice the table does not list
            // (SMSW's 16 bits of CR0, an x87 status-word bit) need not be
            // listed itself.
            let parent = unsafe { archsem_arch_register_parent(arch, reg) };
            if parent.is_null() {
                let info = unsafe { &*archsem_fragment_get_info(fragment) };
                missing
                    .entry((text(reg.name), reg.role, reg.cid, reg.offset, reg.bits))
                    .or_insert_with(|| text(info.disassembly));
            } else if !parent.is_null() {
                let parent = unsafe { &*parent };
                assert!(
                    parent.reg.bits >= reg.offset + reg.bits,
                    "{}",
                    text(reg.name)
                );
            }
        }
        unsafe { archsem_fragment_free(fragment) };
    }
    assert!(
        missing.is_empty(),
        "registers outside the table (name, role, cid, offset, bits) -> example: {missing:#?}"
    );
    println!(
        "arch {arch}: {lifted} of {samples} lifted, {} distinct registers",
        seen.len()
    );
    lifted
}

#[test]
fn every_register_lifted_code_names_is_in_the_table() {
    // x86: random tails behind the opcode maps and prefixes that select them.
    const LEADS: &[&[u8]] = &[
        &[],
        &[0x48],
        &[0x66],
        &[0x0f],
        &[0x48, 0x0f],
        &[0x66, 0x0f],
        &[0xf2, 0x0f],
        &[0xf3, 0x0f],
        &[0x66, 0x0f, 0x38],
        &[0x66, 0x0f, 0x3a],
        &[0xc5],
        &[0xc4],
        &[0x62],
        &[0xd8],
        &[0xd9],
        &[0xdb],
        &[0xdd],
        &[0xdf],
        &[0x41],
        &[0x4d],
    ];
    let x86 = sweep(abi::ARCH_X86_64, 40_000, |rng| {
        let lead = LEADS[(rng.next() % LEADS.len() as u64) as usize];
        let mut bytes = lead.to_vec();
        while bytes.len() < 15 {
            bytes.extend_from_slice(&rng.next().to_le_bytes());
        }
        bytes.truncate(15);
        bytes
    });
    assert!(x86 > 8_000, "{x86}");
    let x86_32 = sweep(abi::ARCH_X86_32, 10_000, |rng| {
        let mut bytes = Vec::new();
        while bytes.len() < 15 {
            bytes.extend_from_slice(&rng.next().to_le_bytes());
        }
        bytes.truncate(15);
        bytes
    });
    assert!(x86_32 > 1_000, "{x86_32}");
    let arm = sweep(abi::ARCH_AARCH64, 40_000, |rng| {
        (rng.next() as u32).to_le_bytes().to_vec()
    });
    assert!(arm > 8_000, "{arm}");
}
