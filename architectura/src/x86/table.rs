//! The x86-64 L1/L2/L3 semantic table.
//!
//! Rows are grouped by baseline category and ISA extension under `table/`.
//! This façade joins those slices in historical order because their decoder-
//! facing indices are stable identities.

use architectura_core::{BinOp, FlagBehavior as F, OpKind, Pattern, RegisterId, SemEntry, UnOp};

use crate::x86::regmap;

const fn bin(op: BinOp) -> OpKind {
    OpKind::Bin(op)
}
const fn un(op: UnOp) -> OpKind {
    OpKind::Un(op)
}
/// An architectural GPR clobber, named by its `regmap` cid (e.g. `regmap::RAX`).
const fn reg(cid: u32) -> RegisterId {
    RegisterId::physical(cid, regmap::ARCH)
}

mod amx;
mod appended_extensions;
mod avx512;
mod avx512_gaps;
mod avx_fma;
mod avx_permute;
mod base;
mod branch;
mod crypto;
mod fp16;
mod knc;
mod legacy_fp_simd;
mod legacy_mode;
mod mmx_profile;
mod opmask;
mod sse_avx_misc;
mod ssse3_sse2;
mod sys_misc;
mod system;
mod system_register_moves;
mod undocumented_legacy;
mod vector_completion;
mod vendor;
mod x87_exact;
mod x87_legacy_tail;
mod xop;

// Keep the category slices in their historical order: decoder-facing semantic
// indices are stable identities and must not change when categories grow.
const TABLE_PARTS: &[&[SemEntry]] = &[
    base::ENTRIES,
    system::ENTRIES,
    legacy_fp_simd::ENTRIES,
    avx_fma::ENTRIES,
    avx512::ENTRIES,
    x87_legacy_tail::ENTRIES,
    vector_completion::ENTRIES,
    opmask::ENTRIES,
    amx::ENTRIES,
    ssse3_sse2::ENTRIES,
    avx_permute::ENTRIES,
    sse_avx_misc::ENTRIES,
    crypto::ENTRIES,
    appended_extensions::ENTRIES,
    legacy_mode::ENTRIES,
    branch::ENTRIES,
    xop::ENTRIES,
    knc::ENTRIES,
    fp16::ENTRIES,
    avx512_gaps::ENTRIES,
    sys_misc::ENTRIES,
    mmx_profile::ENTRIES,
    vendor::ENTRIES,
    x87_exact::ENTRIES,
    undocumented_legacy::ENTRIES,
    system_register_moves::ENTRIES,
];

const fn table_len(parts: &[&[SemEntry]]) -> usize {
    let mut len = 0;
    let mut part = 0;
    while part < parts.len() {
        len += parts[part].len();
        part += 1;
    }
    len
}

const TABLE_LEN: usize = table_len(TABLE_PARTS);

const fn flatten_table<const N: usize>(parts: &[&[SemEntry]]) -> [SemEntry; N] {
    let mut table = [SemEntry::nop(""); N];
    let mut output = 0;
    let mut part = 0;
    while part < parts.len() {
        let mut entry = 0;
        while entry < parts[part].len() {
            table[output] = parts[part][entry];
            output += 1;
            entry += 1;
        }
        part += 1;
    }
    table
}

static X86_SEMANTICS_STORAGE: [SemEntry; TABLE_LEN] = flatten_table(TABLE_PARTS);

/// The complete declarative + procedural x86-64 table, assembled at compile
/// time from extension/category slices. Its historical order defines decoder-
/// facing indices.
pub const X86_SEMANTICS: &[SemEntry] = &X86_SEMANTICS_STORAGE;

// index consts used by tests
pub const IDX_ADD: usize = 0;
pub const IDX_MOV: usize = 27;

#[cfg(test)]
mod tests {
    use super::*;

    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    fn mnemonic_order_fingerprint() -> u64 {
        let mut hash = fnv_bytes(FNV_OFFSET_BASIS, b"archsem-x86-table-v1");
        for entry in X86_SEMANTICS {
            hash = fnv_bytes(hash, &(entry.mnemonic.len() as u64).to_le_bytes());
            hash = fnv_bytes(hash, entry.mnemonic.as_bytes());
        }
        hash
    }

    /// The published index of a row is part of this crate's ABI, so both the row
    /// count and the order fingerprint move only with a reviewed table change.
    /// Last accepted: the four AVX PCMPxSTRx routes (VPCMPESTRI, VPCMPESTRM,
    /// VPCMPISTRI, VPCMPISTRM), appended after their legacy siblings. iced gives
    /// those encodings their own mnemonics and the route key is the uppercased
    /// mnemonic with no V-prefix stripping, so `VEX.128.66.0F3A 60..63 /r ib`
    /// previously resolved to no route and produced none of the six documented
    /// flag writes. Then the four REX.W explicit-length rows (PCMPESTRI64,
    /// PCMPESTRM64 and their VEX twins), likewise appended, and likewise
    /// previously refused because iced spells them with their own mnemonics.
    ///
    /// Then the AMD Lightweight Profiling removal — `SLWPCB`, `LLWPCB`,
    /// `LWPINS`, `LWPVAL`. This is the first accepted change that *removes*
    /// rows rather than appending them, so unlike every prior entry it does
    /// renumber published indices. The blast radius is the tail of
    /// `appended_extensions.rs` only: LWP sat at 1,348..=1,351, so the MPX and
    /// trailing rows after it shift down by four and every index below 1,348 —
    /// `IDX_ADD` and `IDX_MOV` included — is untouched. `SemIndex` is not part
    /// of the canonical wire format and is not persisted by `archsem-record`;
    /// it reaches serialized form only in `archsem-export`'s regenerated
    /// coverage report. Prefer appending; if a future removal has to renumber
    /// rows that consumers do pin, reserve the slot instead.
    ///
    /// Then the twenty legacy-mode rows of `legacy_mode.rs`, appended after
    /// every historical slice: the BCD adjusts and SALC, PUSHA/PUSHAD/POPA/
    /// POPAD, JCXZ/JECXZ/JRCXZ, BOUND, the far CALLF/JMPF/RETF transfers, and
    /// PUSH_SREG/POP_SREG. Every existing index is untouched.
    ///
    /// Then 541 rows appended in ten new slices while closing every remaining
    /// x86 gap: `branch` (JMP, Jcc), `xop`, `knc` (Knights Corner MVEX/VEX
    /// routes), `fp16` (AVX512-FP16), `avx512_gaps`, `sys_misc`, `mmx_profile`,
    /// `vendor` (VIA PadLock, Zhaoxin CCS, Cyrix, 286/386), `x87_exact`, and
    /// `undocumented_legacy` (CL1INVMB, RDUDBG/WRUDBG, 8086 POP CS). The
    /// fingerprint over the first 1,396 rows is still `0xda82_68a9_0d4b_14df`,
    /// so every previously published index is untouched.
    ///
    /// Then the four `system_register_moves` rows (MOV_FROM_CR, MOV_TO_CR,
    /// MOV_FROM_DR, MOV_TO_DR), appended: MOV to and from control and debug
    /// registers leaves the `MOV` row for privilege-checked routes. The
    /// fingerprint over the first 1,937 rows is still `0x3f68_29a6_44f3_d525`.
    #[test]
    fn table_order_and_published_indices_are_stable() {
        assert_eq!(X86_SEMANTICS.len(), 1_941);
        assert_eq!(mnemonic_order_fingerprint(), 0xe93c_3ee2_4f19_2b07);
        assert_eq!(X86_SEMANTICS[IDX_ADD].mnemonic, "ADD");
        assert_eq!(X86_SEMANTICS[IDX_MOV].mnemonic, "MOV");
    }
}
