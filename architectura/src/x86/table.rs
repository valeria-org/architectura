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
    &[SemEntry::native("MPX_INVALID")],
    &[
        SemEntry::native("PUSH2"),
        SemEntry::native("PUSH2P"),
        SemEntry::native("POP2"),
        SemEntry::native("POP2P"),
        SemEntry::native("PUSHP"),
        SemEntry::native("POPP"),
        SemEntry::native("PUSH_REX2"),
        SemEntry::native("POP_REX2"),
        SemEntry::native("JMPABS"),
        SemEntry::native("APX_ADD"),
        SemEntry::native("APX_ADD_NDD"),
        SemEntry::native("APX_ADD_NF"),
        SemEntry::native("APX_ADD_NDD_NF"),
        SemEntry::native("APX_OR"),
        SemEntry::native("APX_OR_NDD"),
        SemEntry::native("APX_OR_NF"),
        SemEntry::native("APX_OR_NDD_NF"),
        SemEntry::native("APX_ADC"),
        SemEntry::native("APX_ADC_NDD"),
        SemEntry::native("APX_SBB"),
        SemEntry::native("APX_SBB_NDD"),
        SemEntry::native("APX_AND"),
        SemEntry::native("APX_AND_NDD"),
        SemEntry::native("APX_AND_NF"),
        SemEntry::native("APX_AND_NDD_NF"),
        SemEntry::native("APX_SUB"),
        SemEntry::native("APX_SUB_NDD"),
        SemEntry::native("APX_SUB_NF"),
        SemEntry::native("APX_SUB_NDD_NF"),
        SemEntry::native("APX_XOR"),
        SemEntry::native("APX_XOR_NDD"),
        SemEntry::native("APX_XOR_NF"),
        SemEntry::native("APX_XOR_NDD_NF"),
        SemEntry::native("APX_INC"),
        SemEntry::native("APX_INC_NDD"),
        SemEntry::native("APX_INC_NF"),
        SemEntry::native("APX_INC_NDD_NF"),
        SemEntry::native("APX_DEC"),
        SemEntry::native("APX_DEC_NDD"),
        SemEntry::native("APX_DEC_NF"),
        SemEntry::native("APX_DEC_NDD_NF"),
        SemEntry::native("APX_NOT"),
        SemEntry::native("APX_NOT_NDD"),
        SemEntry::native("APX_NEG"),
        SemEntry::native("APX_NEG_NDD"),
        SemEntry::native("APX_NEG_NF"),
        SemEntry::native("APX_NEG_NDD_NF"),
        SemEntry::native("APX_ROL"),
        SemEntry::native("APX_ROL_NDD"),
        SemEntry::native("APX_ROL_NF"),
        SemEntry::native("APX_ROL_NDD_NF"),
        SemEntry::native("APX_ROR"),
        SemEntry::native("APX_ROR_NDD"),
        SemEntry::native("APX_ROR_NF"),
        SemEntry::native("APX_ROR_NDD_NF"),
        SemEntry::native("APX_RCL"),
        SemEntry::native("APX_RCL_NDD"),
        SemEntry::native("APX_RCR"),
        SemEntry::native("APX_RCR_NDD"),
        SemEntry::native("APX_SHL"),
        SemEntry::native("APX_SHL_NDD"),
        SemEntry::native("APX_SHL_NF"),
        SemEntry::native("APX_SHL_NDD_NF"),
        SemEntry::native("APX_SHR"),
        SemEntry::native("APX_SHR_NDD"),
        SemEntry::native("APX_SHR_NF"),
        SemEntry::native("APX_SHR_NDD_NF"),
        SemEntry::native("APX_SAR"),
        SemEntry::native("APX_SAR_NDD"),
        SemEntry::native("APX_SAR_NF"),
        SemEntry::native("APX_SAR_NDD_NF"),
        SemEntry::native("APX_SHLD"),
        SemEntry::native("APX_SHLD_NDD"),
        SemEntry::native("APX_SHLD_NF"),
        SemEntry::native("APX_SHLD_NDD_NF"),
        SemEntry::native("APX_SHRD"),
        SemEntry::native("APX_SHRD_NDD"),
        SemEntry::native("APX_SHRD_NF"),
        SemEntry::native("APX_SHRD_NDD_NF"),
        SemEntry::native("APX_CCMP"),
        SemEntry::native("APX_CCMP_FALSE"),
        SemEntry::native("APX_CTEST"),
        SemEntry::native("APX_CTEST_FALSE"),
        SemEntry::native("APX_CFCMOVCC"),
        SemEntry::native("APX_CFCMOVCC_REVERSE"),
        SemEntry::native("APX_CMOVCC_NDD"),
        SemEntry::native("APX_CFCMOVCC_NDD"),
        SemEntry::native("APX_SETCC"),
        SemEntry::native("APX_SETCC_ZU"),
        SemEntry::native("APX_MUL"),
        SemEntry::native("APX_MUL_NF"),
        SemEntry::native("APX_IMUL_ONE"),
        SemEntry::native("APX_IMUL_ONE_NF"),
        SemEntry::native("APX_DIV"),
        SemEntry::native("APX_DIV_NF"),
        SemEntry::native("APX_IDIV"),
        SemEntry::native("APX_IDIV_NF"),
        SemEntry::native("APX_IMUL"),
        SemEntry::native("APX_IMUL_NDD"),
        SemEntry::native("APX_IMUL_NF"),
        SemEntry::native("APX_IMUL_NDD_NF"),
        SemEntry::native("APX_IMUL_IMM"),
        SemEntry::native("APX_IMUL_IMM_ZU"),
        SemEntry::native("APX_IMUL_IMM_NF"),
        SemEntry::native("APX_IMUL_IMM_ZU_NF"),
        SemEntry::native("APX_ADCX"),
        SemEntry::native("APX_ADCX_NDD"),
        SemEntry::native("APX_ADOX"),
        SemEntry::native("APX_ADOX_NDD"),
        SemEntry::native("APX_POPCNT"),
        SemEntry::native("APX_POPCNT_NF"),
        SemEntry::native("APX_TZCNT"),
        SemEntry::native("APX_TZCNT_NF"),
        SemEntry::native("APX_LZCNT"),
        SemEntry::native("APX_LZCNT_NF"),
        SemEntry::native("APX_MOVBE"),
        SemEntry::native("APX_MOVRS"),
        SemEntry::native("APX_CRC32"),
        SemEntry::native("MOVRS"),
        SemEntry::native("APX_ANDN"),
        SemEntry::native("APX_ANDN_NF"),
        SemEntry::native("APX_BEXTR"),
        SemEntry::native("APX_BEXTR_NF"),
        SemEntry::native("APX_BLSI"),
        SemEntry::native("APX_BLSI_NF"),
        SemEntry::native("APX_BLSMSK"),
        SemEntry::native("APX_BLSMSK_NF"),
        SemEntry::native("APX_BLSR"),
        SemEntry::native("APX_BLSR_NF"),
        SemEntry::native("APX_BZHI"),
        SemEntry::native("APX_BZHI_NF"),
        SemEntry::native("APX_MULX"),
        SemEntry::native("APX_PDEP"),
        SemEntry::native("APX_PEXT"),
        SemEntry::native("APX_RORX"),
        SemEntry::native("APX_SARX"),
        SemEntry::native("APX_SHLX"),
        SemEntry::native("APX_SHRX"),
        SemEntry::native("APX_MOVDIRI"),
        SemEntry::native("APX_MOVDIR64B"),
        SemEntry::native("APX_ENQCMD"),
        SemEntry::native("APX_ENQCMDS"),
        SemEntry::native("APX_AADD"),
        SemEntry::native("APX_AAND"),
        SemEntry::native("APX_AOR"),
        SemEntry::native("APX_AXOR"),
        SemEntry::native("APX_RDMSR_IMM"),
        SemEntry::native("VEX_RDMSR_IMM"),
        SemEntry::native("APX_WRMSRNS_IMM"),
        SemEntry::native("VEX_WRMSRNS_IMM"),
        SemEntry::native("URDMSR"),
        SemEntry::native("URDMSR_IMM"),
        SemEntry::native("LEGACY_URDMSR"),
        SemEntry::native("VEX_URDMSR_IMM"),
        SemEntry::native("UWRMSR"),
        SemEntry::native("UWRMSR_IMM"),
        SemEntry::native("LEGACY_UWRMSR"),
        SemEntry::native("VEX_UWRMSR_IMM"),
        SemEntry::native("APX_INVEPT"),
        SemEntry::native("APX_INVPCID"),
        SemEntry::native("APX_INVVPID"),
        SemEntry::native("APX_WRSSD"),
        SemEntry::native("APX_WRSSQ"),
        SemEntry::native("APX_WRUSSD"),
        SemEntry::native("APX_WRUSSQ"),
        SemEntry::native("APX_LDTILECFG"),
        SemEntry::native("APX_STTILECFG"),
        SemEntry::native("APX_TILELOADD"),
        SemEntry::native("APX_TILELOADDT1"),
        SemEntry::native("APX_TILESTORED"),
        SemEntry::native("APX_TILELOADDRS"),
        SemEntry::native("APX_TILELOADDRST1"),
        SemEntry::native("TILELOADDRS"),
        SemEntry::native("TILELOADDRST1"),
        SemEntry::native("APX_KMOVB"),
        SemEntry::native("APX_KMOVW"),
        SemEntry::native("APX_KMOVD"),
        SemEntry::native("APX_KMOVQ"),
        SemEntry::native("APX_CMPCCXADD"),
    ],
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
    /// MPX_INVALID follows them and handles the execution-state-dependent
    /// `#UD` for legacy NOP encodings rejected by the MPX encoding map.
    /// The APX stack-pair rows follow MPX_INVALID, then the REX2 stack
    /// and absolute direct jump rows, followed by APX arithmetic, shifts, and
    /// conditional integer instructions.
    #[test]
    fn table_order_and_published_indices_are_stable() {
        assert_eq!(X86_SEMANTICS.len(), 2_121);
        assert_eq!(mnemonic_order_fingerprint(), 0x3033_0ce0_eb9f_6303);
        assert_eq!(X86_SEMANTICS[IDX_ADD].mnemonic, "ADD");
        assert_eq!(X86_SEMANTICS[IDX_MOV].mnemonic, "MOV");
    }
}
