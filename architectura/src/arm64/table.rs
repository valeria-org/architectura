//! The AArch64 (ARM64) L1/L2 semantic table — mnemonic → (pattern, neutral op,
//! flag behavior). L3 procedural instructions (`LDP`, `BFM`, all NEON/vector
//! and FP conversion/compare/FMA families, scalar FP arithmetic) are
//! [`Pattern::Native`] rows whose semantics come from the arch crate's
//! generated programs; a native row without one is unsupported.
//!
//! Duplicate mnemonics that appear in both the scalar and vector (NEON/FP)
//! extractions keep a single row — the scalar (declarative) form wins, e.g.
//! `ADD`/`SUB`/`MUL`/`AND`/`ORR`/`EOR`/`BIC`/`ORN`/`EON`/`NEG`/`MVN` and the
//! widening `UMULL`/`SMULL`.
//!
//! Rows are grouped by instruction category under `table/`. This façade joins
//! those slices in historical order because their decoder-facing indices are
//! stable identities.

use architectura_core::{BinOp, FlagBehavior as F, OpKind, Pattern, SemEntry, UnOp};

const fn bin(op: BinOp) -> OpKind {
    OpKind::Bin(op)
}

const fn un(op: UnOp) -> OpKind {
    OpKind::Un(op)
}

mod control_flow;
mod crypto;
mod floating_point;
mod lse;
mod memory;
mod neon;
mod scalable;
mod scalar_integer;
mod system;

const APPLE_ENTRIES: &[SemEntry] = &[
    SemEntry::native("MUL53LO"),
    SemEntry::native("MUL53HI"),
    SemEntry::native("WKDMC"),
    SemEntry::native("WKDMD"),
    SemEntry::native("AT_AS1ELX"),
    SemEntry::native("SDSB"),
    SemEntry::native("DC_INCPA4K"),
];

// Keep the category slices in their historical order: decoder-facing semantic
// indices are stable identities and must not change when categories grow.
const TABLE_PARTS: &[&[SemEntry]] = &[
    scalar_integer::ENTRIES,
    memory::ENTRIES,
    neon::BASE_ENTRIES,
    floating_point::BASE_ENTRIES,
    neon::WIDENING_ENTRIES,
    control_flow::ENTRIES,
    system::ENTRIES,
    lse::ENTRIES,
    crypto::BASE_ENTRIES,
    floating_point::SCALAR_EXTENSION_ENTRIES,
    neon::EXTENSION_ENTRIES,
    floating_point::SIMD_EXTENSION_ENTRIES,
    crypto::EXTENSION_ENTRIES,
    neon::BIT_SELECT_ENTRIES,
    memory::UNSCALED_NARROW_ENTRIES,
    neon::PAIRWISE_MINMAX_ENTRIES,
    neon::SHIFT_GAP_ENTRIES,
    neon::REPLICATE_LOAD_ENTRIES,
    neon::POLYNOMIAL_BYTE_ENTRIES,
    memory::ORDERED_NARROW_ENTRIES,
    memory::RCPC_ENTRIES,
    floating_point::MULTIPLY_NEGATE_ENTRIES,
    neon::ABSOLUTE_DIFFERENCE_ENTRIES,
    neon::HALVING_AND_LONG_SHIFT_ENTRIES,
    neon::UNARY_AND_MIXED_SATURATING_ENTRIES,
    neon::ADJUSTED_SHIFT_ENTRIES,
    neon::SATURATING_SHIFT_NARROW_ENTRIES,
    system::CRC_AND_FLAG_ENTRIES,
    neon::INTEGER_ESTIMATE_ENTRIES,
    memory::UNPRIVILEGED_ENTRIES,
    memory::LIMITED_ORDER_ENTRIES,
    system::UNDEFINED_ENTRIES,
    system::RESERVATION_CLEAR_ENTRIES,
    memory::RCPC_PAIR_ENTRIES,
    neon::DOT_PRODUCT_ENTRIES,
    neon::I8MM_ENTRIES,
    floating_point::RECIPROCAL_ENTRIES,
    scalable::ENTRIES,
    system::SUPPLEMENTAL_ENTRIES,
    APPLE_ENTRIES,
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

static ARM64_SEMANTICS_STORAGE: [SemEntry; TABLE_LEN] = flatten_table(TABLE_PARTS);

/// The complete declarative AArch64 table, assembled at compile time from
/// category slices. Its historical order defines decoder-facing indices.
pub const ARM64_SEMANTICS: &[SemEntry] = &ARM64_SEMANTICS_STORAGE;

/// Table index of `SUBS` (flag-setting subtract; used by the crate's tests).
pub const IDX_SUBS: usize = 10;
/// Table index of `CSEL` (conditional select; used by the crate's tests).
pub const IDX_CSEL: usize = 54;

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

    fn mnemonic_order_fingerprint(entries: &[SemEntry]) -> u64 {
        let mut hash = fnv_bytes(FNV_OFFSET_BASIS, b"archsem-arm64-table-v1");
        for entry in entries {
            hash = fnv_bytes(hash, &(entry.mnemonic.len() as u64).to_le_bytes());
            hash = fnv_bytes(hash, entry.mnemonic.as_bytes());
        }
        hash
    }

    #[test]
    fn table_order_and_published_indices_are_stable() {
        assert_eq!(ARM64_SEMANTICS.len(), 1513);
        assert_eq!(
            mnemonic_order_fingerprint(ARM64_SEMANTICS),
            0xbb57_651a_3240_bc42
        );
        assert_eq!(
            mnemonic_order_fingerprint(&ARM64_SEMANTICS[..1512]),
            0x70b1_6fa6_5115_80c8
        );
        assert_eq!(
            mnemonic_order_fingerprint(&ARM64_SEMANTICS[..1508]),
            0xb1cd_c68e_c8b7_9900
        );
        assert_eq!(
            mnemonic_order_fingerprint(&ARM64_SEMANTICS[..1506]),
            0xe5c2_cfb9_f639_786a
        );
        assert_eq!(
            mnemonic_order_fingerprint(&ARM64_SEMANTICS[..1482]),
            0x220168f570c931aa
        );
        // Every previously published index remains stable as families grow.
        assert_eq!(
            mnemonic_order_fingerprint(&ARM64_SEMANTICS[..388]),
            0x702e_5057_cd81_879a
        );
        assert_eq!(
            ARM64_SEMANTICS[388..525]
                .iter()
                .map(|entry| entry.mnemonic)
                .collect::<Vec<_>>(),
            [
                "LDURB",
                "LDURH",
                "LDURSB",
                "LDURSH",
                "LDURSW",
                "STURB",
                "STURH",
                "SMAXP",
                "UMAXP",
                "SMINP",
                "UMINP",
                "SSRA",
                "USRA",
                "SRSRA",
                "URSRA",
                "SHRN",
                "SHRN2",
                "RSHRN",
                "RSHRN2",
                "LD2R",
                "LD3R",
                "LD4R",
                "PMUL",
                "LDARB",
                "LDARH",
                "STLRB",
                "STLRH",
                "LDAPR",
                "LDAPRB",
                "LDAPRH",
                "LDAPUR",
                "LDAPURB",
                "LDAPURH",
                "LDAPURSB",
                "LDAPURSH",
                "LDAPURSW",
                "STLUR",
                "STLURB",
                "STLURH",
                "FNMUL",
                "SABD",
                "UABD",
                "SABA",
                "UABA",
                "SABDL",
                "UABDL",
                "SABDL2",
                "UABDL2",
                "SABAL",
                "UABAL",
                "SABAL2",
                "UABAL2",
                "SHSUB",
                "UHSUB",
                "SHLL",
                "SHLL2",
                "SQABS",
                "SQNEG",
                "SUQADD",
                "USQADD",
                "SRSHL",
                "URSHL",
                "SQSHL",
                "UQSHL",
                "SQRSHL",
                "UQRSHL",
                "SQSHLU",
                "SQSHRN",
                "SQSHRN2",
                "UQSHRN",
                "UQSHRN2",
                "SQRSHRN",
                "SQRSHRN2",
                "UQRSHRN",
                "UQRSHRN2",
                "SQSHRUN",
                "SQSHRUN2",
                "SQRSHRUN",
                "SQRSHRUN2",
                "CRC32B",
                "CRC32H",
                "CRC32W",
                "CRC32X",
                "CRC32CB",
                "CRC32CH",
                "CRC32CW",
                "CRC32CX",
                "CFINV",
                "AXFLAG",
                "XAFLAG",
                "RMIF",
                "SETF8",
                "SETF16",
                "URECPE",
                "URSQRTE",
                "LDTR",
                "LDTRB",
                "LDTRH",
                "LDTRSB",
                "LDTRSH",
                "LDTRSW",
                "STTR",
                "STTRB",
                "STTRH",
                "LDLAR",
                "LDLARB",
                "LDLARH",
                "STLLR",
                "STLLRB",
                "STLLRH",
                "UDF",
                "CLREX",
                "STILP",
                "LDIAPP",
                "SDOT",
                "UDOT",
                "USDOT",
                "SUDOT",
                "SMMLA",
                "UMMLA",
                "USMMLA",
                "FRECPX",
                "FRECPS",
                "FRSQRTS",
                "FRECPE",
                "FRSQRTE",
                "PTRUE",
                "PTRUES",
                "PFALSE",
                "SETFFR",
                "RDFFR",
                "RDFFRS",
                "WRFFR",
                "RDVL",
                "RDSVL",
                "ADDVL",
                "ADDPL",
            ]
        );
        assert_eq!(ARM64_SEMANTICS[IDX_SUBS].mnemonic, "SUBS");
        assert_eq!(ARM64_SEMANTICS[IDX_CSEL].mnemonic, "CSEL");
    }
}
