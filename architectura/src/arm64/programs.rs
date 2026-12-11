//! Micro-op programs for AArch64 — the data form the [`architectura_core::vm`]
//! interpreter runs. These demonstrate the first cut covers ARM too: `CSEL`
//! exercises the [`EvalCond`](architectura_core::vm::MicroOp::EvalCond) macro-op and is
//! byte-identical to the hand-written `CondSelect` pattern; `SUBS` proves the
//! ISA-parameterized flag engine flows through the VM — the carry is ARM's
//! NOT-borrow (`UGe`) polarity, straight from the manifest, with no arch code.

use architectura_core::vm::SemProgram;
use architectura_core::{ChoiceKey, FaultClass, FaultKind, FaultTrigger};

// Every module below includes the Rust that `build.rs` renders from
// `semantics/arm64/*.asem` into `OUT_DIR`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod exclusive_ldst {
    include!(concat!(env!("OUT_DIR"), "/arm64/exclusive_ldst.rs"));
}
pub use exclusive_ldst::{LDAXP, LDAXR, LDXP, LDXR, STLXP, STLXR, STXP, STXR};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod ordered_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/ordered_memory.rs"));
}
pub use ordered_memory::{LDAR, LDARB, LDARH, STLR, STLRB, STLRH};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod limited_order_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/limited_order_memory.rs"));
}
pub(crate) use limited_order_memory::{MRS_lor, MSR_lor};
pub use limited_order_memory::{LDLAR, LDLARB, LDLARH, STLLR, STLLRB, STLLRH};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod unprivileged_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/unprivileged_memory.rs"));
}
pub use unprivileged_memory::{LDTR, LDTRB, LDTRH, LDTRSB, LDTRSH, LDTRSW, STTR, STTRB, STTRH};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod rcpc_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/rcpc_memory.rs"));
}
pub use rcpc_memory::{
    LDAPR, LDAPRB, LDAPRH, LDAPUR, LDAPURB, LDAPURH, LDAPURSB, LDAPURSH, LDAPURSW, STLUR, STLURB,
    STLURH,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod rcpc_pair {
    include!(concat!(env!("OUT_DIR"), "/arm64/rcpc_pair.rs"));
}
pub use rcpc_pair::{LDIAPP, STILP};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod load_store_pair {
    include!(concat!(env!("OUT_DIR"), "/arm64/load_store_pair.rs"));
}
pub use load_store_pair::{LDNP, LDP, LDPSW, STP};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod lse_atomics {
    include!(concat!(env!("OUT_DIR"), "/arm64/lse_atomics.rs"));
}
pub use lse_atomics::{
    CAS, CASP, LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN, STADD, STCLR, STEOR,
    STSET, STSMAX, STSMIN, STUMAX, STUMIN, SWP,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod memory_transfer {
    include!(concat!(env!("OUT_DIR"), "/arm64/memory_transfer.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod structured_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/structured_memory.rs"));
}
pub use structured_memory::{LD1, LD1R, LD2, LD3, LD4, ST1, ST2, ST3, ST4};
// Scalar CSSC/CMPBR, system, pointer-authentication, checked-pointer, Apple
// and decoder-extension routes; each owning module selects the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_cssc_cmpbr {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_cssc_cmpbr.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_apple {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_apple.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_decoder_ext {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_decoder_ext.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_pauth {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_pauth.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod conditional_fault {
    include!(concat!(env!("OUT_DIR"), "/arm64/conditional_fault.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_lrcpc {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_lrcpc.rs"));
}

#[allow(unused_imports)]
pub(crate) mod scoped_release {
    include!(concat!(env!("OUT_DIR"), "/arm64/scoped_release.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_pointer {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_pointer.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_system_binding {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_system_binding.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sysptr_system_state {
    include!(concat!(env!("OUT_DIR"), "/arm64/sysptr_system_state.rs"));
}
// MOPS, LS64, RCW, LSE128 pair, unprivileged atomic/pair and MTE tag-memory
// routes; each owning module selects the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_atomic_extra {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_atomic_extra.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_ls64 {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_ls64.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_lse_pair {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_lse_pair.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_memory_pair_extra {
    include!(concat!(
        env!("OUT_DIR"),
        "/arm64/memext_memory_pair_extra.rs"
    ));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_mops {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_mops.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_mte_memory {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_mte_memory.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod memext_rcw {
    include!(concat!(env!("OUT_DIR"), "/arm64/memext_rcw.rs"));
}
// LUTI2/LUTI4 (Advanced SIMD, SVE, SME2 ZT0) routes; vector_lookup.rs selects
// the route from the decoded form.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod neon_lookup_luti {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_lookup_luti.rs"));
}
// The `vector_overlap` write hook bracketing fixed-width V writes through the
// overlapping Z storage; vector_state.rs applies it.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod neon_vector_state {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_vector_state.rs"));
}
// SME mode, ZA/ZT0 storage, tile/array moves and multi-vector group routes;
// each owning module (sme*.rs) selects the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_array {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_array.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_mode {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_mode.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_group {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_group.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_storage {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_storage.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_tile {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_tile.rs"));
}
// SME integer/FP/quarter-tile outer products, multi-vector multiply-add,
// integer/FP conversions and LUTI6; sme_outer.rs, sme_fp_outer.rs,
// sme_mop4.rs, sme_multiply.rs, sme_convert.rs, sme_fp_convert.rs and
// sme_luti6.rs select the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_fp_convert {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_fp_convert.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_fp_outer {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_fp_outer.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_integer_convert {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_integer_convert.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_integer_outer {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_integer_outer.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_luti6 {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_luti6.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_mop4 {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_mop4.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_multiply {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_multiply.rs"));
}
// SVE contiguous/structured/gather/scatter/first-fault/replicating memory,
// SVE prefetch and SME2 multi-vector memory routes; sve_memory.rs,
// sve_prefetch.rs and sme_memory.rs select the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sme_mem_group {
    include!(concat!(env!("OUT_DIR"), "/arm64/sme_mem_group.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_mem_access {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_mem_access.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_mem_prefetch {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_mem_prefetch.rs"));
}

/// Generated AArch64 load/store routes. Only decoded-form selection lives
/// here: the non-temporal pair hints share their base pair route and the
/// `LDnR` replicating loads share the `LD1R` route.
fn memory_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    let route = match mnemonic {
        "STNP" => "STP",
        "LD2R" | "LD3R" | "LD4R" => "LD1R",
        route => route,
    };
    exclusive_ldst::program_for(route)
        .or_else(|| ordered_memory::program_for(route))
        .or_else(|| limited_order_memory::program_for(route))
        .or_else(|| unprivileged_memory::program_for(route))
        .or_else(|| rcpc_memory::program_for(route))
        .or_else(|| rcpc_pair::program_for(route))
        .or_else(|| load_store_pair::program_for(route))
        .or_else(|| lse_atomics::program_for(route))
        .or_else(|| memory_transfer::program_for(route))
        .or_else(|| structured_memory::program_for(route))
}

/// ARM64 policy selectors for an ordered pair whose member width is half the
/// root transfer width. The root is 64 or 128 bits. Resolve guest alignment,
/// SCTLR.nAA, FEAT_LSE2, translation attributes and MemSingleGranule before
/// effects. In a qualifying granule the whole access can be indivisible;
/// otherwise aligned members are separate units, and permitted unaligned
/// accesses can split into byte units. Never substitute unconditional whole-
/// pair atomicity or unconditional independent member atomics. Member order is
/// low-address first for selector 0x52430001 and high-address first for
/// selector 0x52430002. These are stable architecture-owned v1 identities.
pub const A64_RCPC3_PAIR_LOW_FIRST: architectura_core::GuestAtomicityPolicy =
    architectura_core::GuestAtomicityPolicy::new(
        architectura_core::Architecture::ARM64,
        0x5243_0001,
    );
pub const A64_RCPC3_PAIR_HIGH_FIRST: architectura_core::GuestAtomicityPolicy =
    architectura_core::GuestAtomicityPolicy::new(
        architectura_core::Architecture::ARM64,
        0x5243_0002,
    );
/// Resolve the 32-byte SVE octaword transfer using the guest's architectural
/// alignment and translation attributes. Any split units retain the root
/// acquire-per-location or release ordering, respectively.
pub const A64_SVE_LRCPC_OCTAWORD: architectura_core::GuestAtomicityPolicy =
    architectura_core::GuestAtomicityPolicy::new(
        architectura_core::Architecture::ARM64,
        0x5356_4301,
    );
pub const STILP_OVERLAP_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_3453_5449_4c50);
pub const LDIAPP_WB_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4449_5742);
pub const LDIAPP_RT_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4449_5254);
pub const LDIAPP_JOINT_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4449_4a54);

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_absolute_difference {
    include!(concat!(
        env!("OUT_DIR"),
        "/arm64/neon_absolute_difference.rs"
    ));
}
pub use neon_absolute_difference::{
    SABA, SABAL, SABAL2, SABD, SABDL, SABDL2, UABA, UABAL, UABAL2, UABD, UABDL, UABDL2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_dot_product {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_dot_product.rs"));
}
pub use neon_dot_product::{SDOT, UDOT};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_high_narrow_sat {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_high_narrow_sat.rs"));
}
pub use neon_high_narrow_sat::{
    ADDHN, ADDHN2, RADDHN, RADDHN2, RSUBHN, RSUBHN2, SQXTN, SQXTN2, SQXTUN, SQXTUN2, SUBHN, SUBHN2,
    UQXTN, UQXTN2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_i8mm {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_i8mm.rs"));
}
pub use neon_i8mm::{SMMLA, SUDOT, UMMLA, USDOT, USMMLA};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_integer_estimate {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_integer_estimate.rs"));
}
pub use neon_integer_estimate::{URECPE, URSQRTE};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_unary_mixed_saturating {
    include!(concat!(
        env!("OUT_DIR"),
        "/arm64/neon_unary_mixed_saturating.rs"
    ));
}
pub use neon_unary_mixed_saturating::{SQABS, SQNEG, SUQADD, USQADD};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_widen_binop {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_widen_binop.rs"));
}
pub use neon_widen_binop::{
    SADDL, SADDL2, SADDW, SADDW2, SSUBL, SSUBL2, SSUBW, SSUBW2, UADDL, UADDL2, UADDW, UADDW2,
    USUBL, USUBL2, USUBW, USUBW2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_widen_mul {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_widen_mul.rs"));
}
pub use neon_widen_mul::{
    SMLAL, SMLAL2, SMLSL, SMLSL2, SMULL, SMULL2, SQDMLAL, SQDMLAL2, SQDMLSL, SQDMLSL2, SQDMULH,
    SQDMULL, SQDMULL2, SQRDMLAH, SQRDMLSH, SQRDMULH, UMLAL, UMLAL2, UMLSL, UMLSL2, UMULL, UMULL2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_widen_narrow {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_widen_narrow.rs"));
}
pub use neon_widen_narrow::{SSHLL, SSHLL2, SXTL, SXTL2, USHLL, USHLL2, UXTL, UXTL2, XTN, XTN2};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_permute {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_permute.rs"));
}
pub use neon_permute::{
    ADDP, EXT, REV16, REV32, REV64, TBL, TBX, TRN1, TRN2, UZP1, UZP2, ZIP1, ZIP2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_moves_imm {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_moves_imm.rs"));
}
pub use neon_moves_imm::{DUP, INS, MOV, MOVI, MOVK, MVNI, SMOV, UMOV};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_estimates {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_estimates.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_reciprocal {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_reciprocal.rs"));
}
pub use fp_estimates::{FRECPE, FRSQRTE};
pub use fp_reciprocal::{FRECPS, FRECPX, FRSQRTS};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_sign {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_sign.rs"));
}
pub use fp_sign::{FABS, FNEG};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_round {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_round.rs"));
}
pub use fp_round::{FRINTA, FRINTI, FRINTM, FRINTN, FRINTP, FRINTX, FRINTZ};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_range_round {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_range_round.rs"));
}
pub use fp_range_round::{FRINT32X, FRINT32Z, FRINT64X, FRINT64Z};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_mask_compare {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_mask_compare.rs"));
}
pub(crate) use fp_mask_compare::FCMEQ_APPLE_PRSV;
pub use fp_mask_compare::{FACGE, FACGT, FCMEQ, FCMGE, FCMGT, FCMLE, FCMLT};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod sve_predicate {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_predicate.rs"));
}
pub use sve_predicate::{
    ADDPL, ADDVL, PFALSE, PTRUE, PTRUES, RDFFR, RDFFRS, RDSVL, RDVL, SETFFR, WRFFR,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_last {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_last.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_logic {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_logic.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_counter {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_counter.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_extra {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_extra.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_compare {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_compare.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_pred_count {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_pred_count.rs"));
}
/// SVE/SVE2 integer, permute, widening and checked-pointer forms.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_integer {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_integer.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_minmax {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_minmax.rs"));
}
pub(crate) use fp_minmax::FMAX_APPLE_PRSV;
pub use fp_minmax::{FMAX, FMAXNM, FMIN, FMINNM};
pub(crate) use fp_minmax::{FMAX_APPLE_AFP, FMAX_APPLE_AFP_PRSV, FMIN_APPLE_AFP};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_minmax_reduce {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_minmax_reduce.rs"));
}
pub use fp_minmax_reduce::{FMAXNMP, FMAXNMV, FMAXP, FMAXV, FMINNMP, FMINNMV, FMINP, FMINV};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_compare {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_compare.rs"));
}
pub use fp_compare::{FCCMP, FCCMPE, FCMP, FCMPE};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_js_convert {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_js_convert.rs"));
}
pub use fp_js_convert::FJCVTZS;
// SVE floating-point arithmetic, compare, reduction, estimate/rounding and
// accelerator routes; sve_fp*.rs selects the route.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_fp_arith {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_fp_arith.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_fp_compare {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_fp_compare.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_fp_reduce {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_fp_reduce.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_fp_special {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_fp_special.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_fp_trig {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_fp_trig.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_scalar_arith {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_scalar_arith.rs"));
}
pub use fp_scalar_arith::{
    FABD, FADD, FCSEL, FDIV, FMADD, FMOV, FMSUB, FMUL, FMULX, FNMADD, FNMSUB, FSQRT, FSUB,
};
pub(crate) use fp_scalar_arith::{
    FADD_APPLE_PRSV, FCSEL_APPLE_PRSV, FDIV_APPLE_PRSV, FMADD_APPLE_PRSV, FMUL_APPLE_PRSV,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod apple_afp_fmul {
    include!(concat!(env!("OUT_DIR"), "/arm64/apple_afp_fmul.rs"));
}
pub(crate) use apple_afp_fmul::{FMUL_APPLE_AFP, FMUL_APPLE_AFP_PRSV};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod fp_multiply_negate {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_multiply_negate.rs"));
}
pub use fp_multiply_negate::FNMUL;
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod fp_convert {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_convert.rs"));
}
pub use fp_convert::{
    FCVT, FCVTAS, FCVTAU, FCVTL, FCVTL2, FCVTMS, FCVTMU, FCVTN, FCVTN2, FCVTNS, FCVTNU, FCVTPS,
    FCVTPU, FCVTXN, FCVTXN2, FCVTZS, FCVTZU, SCVTF, UCVTF,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod scalar_alu_flags {
    include!(concat!(env!("OUT_DIR"), "/arm64/scalar_alu_flags.rs"));
}
pub use scalar_alu_flags::{
    ASR, BIC, CLS, CSEL, LSL, LSR, NGC, NGCS, ORR, REV, ROR, SBC, SBCS, SDIV, UDIV,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod scalar_int_alu {
    include!(concat!(env!("OUT_DIR"), "/arm64/scalar_int_alu.rs"));
}
pub use scalar_int_alu::{
    ADC, ADCS, ADD, ADDS, AND, ANDS, BICS, CLZ, CMN, CMP, CNT, CSET, CSETM, EON, EOR, HINT, MOVN,
    MOVZ, MVN, NEG, NOP, ORN, RBIT, SUB, SUBS, SXTB, SXTH, SXTW, TST, UXTB, UXTH,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod conditional_ops {
    include!(concat!(env!("OUT_DIR"), "/arm64/conditional_ops.rs"));
}
pub use conditional_ops::{CCMN, CCMP, CINC, CNEG, CSINC, CSINV, CSNEG};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod bitfield {
    include!(concat!(env!("OUT_DIR"), "/arm64/bitfield.rs"));
}
pub use bitfield::{BFI, BFM, BFXIL, EXTR, SBFIZ, SBFM, SBFX, UBFIZ, UBFM, UBFX};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod multiply_scalar {
    include!(concat!(env!("OUT_DIR"), "/arm64/multiply_scalar.rs"));
}
pub use multiply_scalar::{
    MADD, MNEG, MSUB, SMADDL, SMNEGL, SMSUBL, SMULH, UMADDL, UMNEGL, UMSUBL, UMULH,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod crc_and_flags {
    include!(concat!(env!("OUT_DIR"), "/arm64/crc_and_flags.rs"));
}
pub use crc_and_flags::{
    AXFLAG, CFINV, CRC32B, CRC32CB, CRC32CH, CRC32CW, CRC32CX, CRC32H, CRC32W, CRC32X, RMIF,
    SETF16, SETF8, XAFLAG,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod branch_misc {
    include!(concat!(env!("OUT_DIR"), "/arm64/branch_misc.rs"));
}
pub use branch_misc::{ADR, ADRP, BL, BLR, BR, RET};
pub(crate) use branch_misc::{BLR_GCS, BL_GCS, RET_GCS};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod system_barriers {
    include!(concat!(env!("OUT_DIR"), "/arm64/system_barriers.rs"));
}
pub use system_barriers::{
    BRK, CLREX, DMB, DSB, HLT, HVC, ISB, MRS, MSR, PRFM, PRFUM, SMC, SVC, UDF,
};
pub(crate) use system_barriers::{MRS_APPLE_ASPSR, MSR_APPLE_ASPSR};
pub(crate) use system_barriers::{MRS_DAIF, MSR_DAIF, MSR_DAIF_IMMEDIATE};
pub(crate) use system_barriers::{
    MRS_GCS_CONTROL, MRS_GCS_POINTER, MSR_GCS_CONTROL, MSR_GCS_EXCEPTION, MSR_GCS_POINTER,
};
pub(crate) use system_barriers::{MRS_RCW_MASK, MSR_RCW_MASK};
pub(crate) use system_barriers::{
    MRS_STACK_CONTROL, MSR_STACK_CONTROL, MSR_STACK_CONTROL_IMMEDIATE,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod apple_afpcr {
    include!(concat!(env!("OUT_DIR"), "/arm64/apple_afpcr.rs"));
}
pub(crate) use apple_afpcr::{MRS_APPLE_AFPCR, MSR_APPLE_AFPCR};
pub(crate) fn state_register_program(
    mnemonic: &str,
    insn: &architectura_core::ValidatedInsn,
) -> Option<&'static SemProgram> {
    use architectura_core::{InsnView, OperandView};

    let read = match mnemonic {
        "MRS" => true,
        "MSR" => false,
        _ => return None,
    };
    if insn.operand_count() != 2 {
        return None;
    }
    let OperandView::SystemRegister(selector) = insn.operand(usize::from(read)) else {
        return None;
    };
    let apflg = insn.aarch64_apple_apflg_implemented();
    match (selector.encoding(), read) {
        (super::regmap::NZCV_SELECTOR, true) if apflg => Some(&system_barriers::MRS_NZCV_APFLG),
        (super::regmap::NZCV_SELECTOR, false) if apflg => Some(&system_barriers::MSR_NZCV_APFLG),
        (super::regmap::PAR_EL1_SELECTOR, true) => Some(&system_barriers::MRS_PAR),
        (super::regmap::PAR_EL1_SELECTOR, false) => Some(&system_barriers::MSR_PAR),
        (super::regmap::NZCV_SELECTOR, true) => Some(&system_barriers::MRS_NZCV),
        (super::regmap::NZCV_SELECTOR, false) => Some(&system_barriers::MSR_NZCV),
        _ => None,
    }
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod execution_hints {
    include!(concat!(env!("OUT_DIR"), "/arm64/execution_hints.rs"));
}
pub use execution_hints::YIELD;
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod scalar_int_modifiers {
    include!(concat!(env!("OUT_DIR"), "/arm64/scalar_int_modifiers.rs"));
}
pub use scalar_int_modifiers::{
    ADDS_EXTENDED, ADDS_SHIFTED, ADD_EXTENDED, ADD_SHIFTED, ANDS_SHIFTED, AND_SHIFTED,
    BICS_SHIFTED, BIC_SHIFTED, EON_SHIFTED, EOR_SHIFTED, ORN_SHIFTED, ORR_SHIFTED, SUBS_EXTENDED,
    SUBS_SHIFTED, SUB_EXTENDED, SUB_SHIFTED,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod vecfp_fused_accumulate {
    include!(concat!(env!("OUT_DIR"), "/arm64/vecfp_fused_accumulate.rs"));
}
pub use vecfp_fused_accumulate::{FMLA, FMLS};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod vecfp_pairwise_add {
    include!(concat!(env!("OUT_DIR"), "/arm64/vecfp_pairwise_add.rs"));
}
pub use vecfp_pairwise_add::FADDP;
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod crypto_aes_pmull {
    include!(concat!(env!("OUT_DIR"), "/arm64/crypto_aes_pmull.rs"));
}
pub use crypto_aes_pmull::{AESD, AESE, AESIMC, AESMC, PMULL, PMULL2};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod crypto_sha {
    include!(concat!(env!("OUT_DIR"), "/arm64/crypto_sha.rs"));
}
pub use crypto_sha::{
    SHA1C, SHA1H, SHA1M, SHA1P, SHA1SU0, SHA1SU1, SHA256H, SHA256H2, SHA256SU0, SHA256SU1, SHA512H,
    SHA512H2, SHA512SU0, SHA512SU1,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod crypto_sha3_sm {
    include!(concat!(env!("OUT_DIR"), "/arm64/crypto_sha3_sm.rs"));
}
pub use crypto_sha3_sm::{
    BCAX, EOR3, RAX1, SM3PARTW1, SM3PARTW2, SM3SS1, SM3TT1A, SM3TT1B, SM3TT2A, SM3TT2B, SM4E,
    SM4EKEY, XAR,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_polynomial_byte {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_polynomial_byte.rs"));
}
pub use neon_polynomial_byte::PMUL;
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_alu_minmax {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_alu_minmax.rs"));
}
pub use neon_alu_minmax::{ABS, MLA, MLS, SMAX, SMIN, UMAX, UMIN};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_saturating {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_saturating.rs"));
}
pub use neon_saturating::{SQADD, SQSUB, UQADD, UQSUB};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_halving {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_halving.rs"));
}
pub use neon_halving::{SHADD, SHSUB, SRHADD, UHADD, UHSUB, URHADD};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_shift {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_shift.rs"));
}
pub use neon_shift::{SHL, SLI, SRI, SRSHR, SSHL, SSHR, URSHR, USHL, USHR};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_shift_accumulate {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_shift_accumulate.rs"));
}
pub use neon_shift_accumulate::{SRSRA, SSRA, URSRA, USRA};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_shift_narrow {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_shift_narrow.rs"));
}
pub use neon_shift_narrow::{RSHRN, RSHRN2, SHRN, SHRN2};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_saturating_shift_narrow {
    include!(concat!(
        env!("OUT_DIR"),
        "/arm64/neon_saturating_shift_narrow.rs"
    ));
}
pub use neon_saturating_shift_narrow::{
    SQRSHRN, SQRSHRN2, SQRSHRUN, SQRSHRUN2, SQSHRN, SQSHRN2, SQSHRUN, SQSHRUN2, UQRSHRN, UQRSHRN2,
    UQSHRN, UQSHRN2,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_adjusted_shift {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_adjusted_shift.rs"));
}
pub use neon_adjusted_shift::{SQRSHL, SQSHL, SQSHLU, SRSHL, UQRSHL, UQSHL, URSHL};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_long_shift {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_long_shift.rs"));
}
pub use neon_long_shift::{SHLL, SHLL2};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_compare {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_compare.rs"));
}
pub use neon_compare::{CMEQ, CMGE, CMGT, CMHI, CMHS, CMLE, CMLT, CMTST};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_int_reduce {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_int_reduce.rs"));
}
pub use neon_int_reduce::{
    ADDV, SADALP, SADDLP, SADDLV, SMAXV, SMINV, UADALP, UADDLP, UADDLV, UMAXV, UMINV,
};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_pairwise_minmax {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_pairwise_minmax.rs"));
}
pub use neon_pairwise_minmax::{SMAXP, SMINP, UMAXP, UMINP};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod neon_mul_select {
    include!(concat!(env!("OUT_DIR"), "/arm64/neon_mul_select.rs"));
}
pub use neon_mul_select::{BIF, BIT, BSL, MUL};
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod fp_absolute_minmax {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_absolute_minmax.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod fp8_dot_mla {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp8_dot_mla.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod fp_scale_pow2 {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp_scale_pow2.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod fp8_conversion {
    include!(concat!(env!("OUT_DIR"), "/arm64/fp8_conversion.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod bf_lsfe_atomic {
    include!(concat!(env!("OUT_DIR"), "/arm64/bf_lsfe_atomic.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod bf_convert {
    include!(concat!(env!("OUT_DIR"), "/arm64/bf_convert.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod bf_fp_complex {
    include!(concat!(env!("OUT_DIR"), "/arm64/bf_fp_complex.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod bf_fp_matrix {
    include!(concat!(env!("OUT_DIR"), "/arm64/bf_fp_matrix.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod bf_vector_arith {
    include!(concat!(env!("OUT_DIR"), "/arm64/bf_vector_arith.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_misc_narrow {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_misc_narrow.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod tindex_transition {
    include!(concat!(env!("OUT_DIR"), "/arm64/tindex_transition.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_misc_reduce {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_misc_reduce.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_misc_crypto {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_misc_crypto.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod sve_misc_latest {
    include!(concat!(env!("OUT_DIR"), "/arm64/sve_misc_latest.rs"));
}

/// Selection within one execution: 0=NONE, 1=UNKNOWN, 2=UNDEF, 3=NOP.
pub const STLR_OVERLAP_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_3453_544c_5200);
/// Architectural undefined-instruction exception, restarting at the instruction.
pub const AARCH64_UNDEFINED_INSTRUCTION: FaultKind = FaultKind::new(
    "aarch64.undefined_instruction",
    FaultTrigger::Undefined,
    FaultClass::Fault,
);
pub const STLR_OVERLAP_UNDEFINED: FaultKind = AARCH64_UNDEFINED_INSTRUCTION;
/// Selection within one execution: 0=WBSUPPRESS, 1=UNKNOWN, 2=UNDEF, 3=NOP.
pub const LDAPR_OVERLAP_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4441_5052);
pub const LDAPR_OVERLAP_UNDEFINED: FaultKind = STLR_OVERLAP_UNDEFINED;

/// LDR, LDRB/H and LDRSB/SH/SW GPR writeback overlap.
/// 0 = suppress writeback, 1 = unknown X base, 2 = undefined instruction, 3 = NOP.
pub const LDR_OVERLAP_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4452_0000);
/// STR and STRB/H GPR writeback overlap.
/// 0 = store original value, 1 = store unknown value, 2 = undefined instruction, 3 = NOP.
pub const STR_OVERLAP_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_3453_5452_0000);

/// LDP/LDPSW base overlap, with the same four selections as LDR.
pub const LDP_WB_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4450_5742);
/// Pair destination overlap: 0 = unknown results, 1 = undefined, 2 = NOP.
pub const LDP_RT_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_344c_4450_5254);
/// STP base overlap, with the same four selections as STR.
pub const STP_WB_CHOICE_KEY: ChoiceKey = ChoiceKey::new(0x4136_3453_5450_5742);

pub(crate) fn apple_apflg_program(mnemonic: &str) -> Option<&'static SemProgram> {
    Some(match mnemonic {
        "ADDS" => &scalar_int_alu::ADDS_APFLG,
        "SUBS" => &scalar_int_alu::SUBS_APFLG,
        "ADCS" => &scalar_int_alu::ADCS_APFLG,
        "SBCS" => &scalar_alu_flags::SBCS_APFLG,
        "NGCS" => &scalar_alu_flags::NGCS_APFLG,
        "ANDS" => &scalar_int_alu::ANDS_APFLG,
        "BICS" => &scalar_int_alu::BICS_APFLG,
        "CMP" => &scalar_int_alu::CMP_APFLG,
        "CMN" => &scalar_int_alu::CMN_APFLG,
        "TST" => &scalar_int_alu::TST_APFLG,
        "CCMP" => &conditional_ops::CCMP_APFLG,
        "AXFLAG" => &crc_and_flags::AXFLAG_APFLG,
        "XAFLAG" => &crc_and_flags::XAFLAG_APFLG,
        _ => return None,
    })
}

/// The generated route for a scalar shifted-register form (`<MNEMONIC>.shifted`).
pub fn shifted_register_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    Some(match mnemonic {
        "ADD" => &ADD_SHIFTED,
        "ADDS" => &ADDS_SHIFTED,
        "SUB" => &SUB_SHIFTED,
        "SUBS" => &SUBS_SHIFTED,
        "AND" => &AND_SHIFTED,
        "ANDS" => &ANDS_SHIFTED,
        "ORR" => &ORR_SHIFTED,
        "ORN" => &ORN_SHIFTED,
        "EOR" => &EOR_SHIFTED,
        "EON" => &EON_SHIFTED,
        "BIC" => &BIC_SHIFTED,
        "BICS" => &BICS_SHIFTED,
        _ => return None,
    })
}

/// The generated route for a scalar extended-register form (`<MNEMONIC>.extended`).
pub fn extended_register_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    Some(match mnemonic {
        "ADD" => &ADD_EXTENDED,
        "ADDS" => &ADDS_EXTENDED,
        "SUB" => &SUB_EXTENDED,
        "SUBS" => &SUBS_EXTENDED,
        _ => return None,
    })
}

/// The mnemonic→program override table (arm64), consulted by [`crate::arm64::lift`].
pub fn program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    if let Some(program) = crate::arm64::scalable::prototype_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = memory_program_for(mnemonic) {
        return Some(program);
    }
    Some(match mnemonic {
        "PTRUE" => &PTRUE,
        "PTRUES" => &PTRUES,
        "PFALSE" => &PFALSE,
        "SETFFR" => &SETFFR,
        "RDFFR" => &RDFFR,
        "RDFFRS" => &RDFFRS,
        "WRFFR" => &WRFFR,
        "RDVL" => &RDVL,
        "RDSVL" => &RDSVL,
        "ADDVL" => &ADDVL,
        "ADDPL" => &ADDPL,

        "URECPE" => &URECPE,
        "URSQRTE" => &URSQRTE,
        "CRC32B" => &CRC32B,
        "CRC32H" => &CRC32H,
        "CRC32W" => &CRC32W,
        "CRC32X" => &CRC32X,
        "CRC32CB" => &CRC32CB,
        "CRC32CH" => &CRC32CH,
        "CRC32CW" => &CRC32CW,
        "CRC32CX" => &CRC32CX,
        "CFINV" => &CFINV,
        "AXFLAG" => &AXFLAG,
        "XAFLAG" => &XAFLAG,
        "RMIF" => &RMIF,
        "SETF8" => &SETF8,
        "SETF16" => &SETF16,

        "BL" => &BL,
        "BLR" => &BLR,
        "BR" => &BR,
        "RET" => &RET,
        "ADR" => &ADR,
        "ADRP" => &ADRP,
        "ORR" => &ORR,
        "BIC" => &BIC,
        "LSL" => &LSL,
        "LSR" => &LSR,
        "ASR" => &ASR,
        "ROR" => &ROR,
        "UDIV" => &UDIV,
        "SDIV" => &SDIV,
        "MADD" => &MADD,
        "MSUB" => &MSUB,
        "MNEG" => &MNEG,
        // base integer rows parameterized by their table entry
        "ADD" => &ADD,
        "ADDS" => &ADDS,
        "ADC" => &ADC,
        "ADCS" => &ADCS,
        "SUB" => &SUB,
        "SUBS" => &SUBS,
        "AND" => &AND,
        "ANDS" => &ANDS,
        "ORN" => &ORN,
        "EOR" => &EOR,
        "EON" => &EON,
        "BICS" => &BICS,
        "MVN" => &MVN,
        "MOVN" => &MOVN,
        "NEG" => &NEG,
        "CLZ" => &CLZ,
        "RBIT" => &RBIT,
        "CNT" => &CNT,
        "SXTB" => &SXTB,
        "SXTH" => &SXTH,
        "SXTW" => &SXTW,
        "UXTB" => &UXTB,
        "UXTH" => &UXTH,
        "MOVZ" => &MOVZ,
        "CMP" => &CMP,
        "CMN" => &CMN,
        "TST" => &TST,
        "CSEL" => &CSEL,
        "CSET" => &CSET,
        "CSETM" => &CSETM,
        "NOP" => &NOP,
        "HINT" => &HINT,
        "HINTE" => &scalar_int_alu::HINTE,
        "SBC" => &SBC,
        "SBCS" => &SBCS,
        "NGC" => &NGC,
        "NGCS" => &NGCS,
        "CLS" => &CLS,
        "REV" => &REV,
        "CSINC" => &CSINC,
        "CSINV" => &CSINV,
        "CSNEG" => &CSNEG,
        "CINC" => &CINC,
        "CNEG" => &CNEG,
        "MOV" => &MOV,
        // scalar floating-point
        "FMOV" => &FMOV,
        "FADD" => &FADD,
        "FSUB" => &FSUB,
        "FMUL" => &FMUL,
        "FMULX" => &FMULX,
        "FNMUL" => &FNMUL,
        "FDIV" => &FDIV,
        "FSQRT" => &FSQRT,
        "FNEG" => &FNEG,
        "FABS" => &FABS,
        "FRINT32X" => &FRINT32X,
        "FRINT32Z" => &FRINT32Z,
        "FRINT64X" => &FRINT64X,
        "FRINT64Z" => &FRINT64Z,
        "FMADD" => &FMADD,
        "FMSUB" => &FMSUB,
        "FNMADD" => &FNMADD,
        "FNMSUB" => &FNMSUB,
        "FCSEL" => &FCSEL,
        "FCVT" => &FCVT,
        "FCVTL" => &FCVTL,
        "FCVTL2" => &FCVTL2,
        "FCVTN" => &FCVTN,
        "FCVTN2" => &FCVTN2,
        "FCVTXN" => &FCVTXN,
        "FCVTXN2" => &FCVTXN2,
        "SCVTF" => &SCVTF,
        "UCVTF" => &UCVTF,
        "FCVTAS" => &FCVTAS,
        "FCVTAU" => &FCVTAU,
        "FCVTNS" => &FCVTNS,
        "FCVTNU" => &FCVTNU,
        "FCVTMS" => &FCVTMS,
        "FCVTMU" => &FCVTMU,
        "FCVTPS" => &FCVTPS,
        "FCVTPU" => &FCVTPU,
        "FCVTZS" => &FCVTZS,
        "FCVTZU" => &FCVTZU,
        "SDOT" => &SDOT,
        "UDOT" => &UDOT,
        "USDOT" => &USDOT,
        "SUDOT" => &SUDOT,
        "SMMLA" => &SMMLA,
        "UMMLA" => &UMMLA,
        "USMMLA" => &USMMLA,
        "FRECPX" => &FRECPX,
        "FRECPS" => &FRECPS,
        "FRSQRTS" => &FRSQRTS,
        "FRECPE" => &FRECPE,
        "FRSQRTE" => &FRSQRTE,
        // system & barriers
        "DMB" => &DMB,
        "DSB" => &DSB,
        "ISB" => &ISB,
        "PRFM" => &PRFM,
        "PRFUM" => &PRFUM,
        "YIELD" => &YIELD,
        "WFE" => &execution_hints::WFE,
        "WFI" => &execution_hints::WFI,
        "SEV" => &execution_hints::SEV,
        "SEVL" => &execution_hints::SEVL,
        "ESB" => &execution_hints::ESB,
        "PSB" => &execution_hints::PSB,
        "CSDB" => &execution_hints::CSDB,
        "SVC" => &SVC,
        "HVC" => &HVC,
        "SMC" => &SMC,
        "BRK" => &BRK,
        "HLT" => &HLT,
        "UDF" => &UDF,
        "CLREX" => &CLREX,
        "MRS" => &MRS,
        "MSR" => &MSR,
        // NEON crypto
        "PMULL" => &PMULL,
        "PMULL2" => &PMULL2,
        "PMUL" => &PMUL,
        // crypto — AES
        "AESE" => &AESE,
        "AESD" => &AESD,
        "AESMC" => &AESMC,
        "AESIMC" => &AESIMC,
        // crypto — SHA-256
        "SHA256H" => &SHA256H,
        "SHA256H2" => &SHA256H2,
        "SHA256SU0" => &SHA256SU0,
        "SHA256SU1" => &SHA256SU1,
        // crypto — SHA-1
        "SHA1C" => &SHA1C,
        "SHA1P" => &SHA1P,
        "SHA1M" => &SHA1M,
        "SHA1H" => &SHA1H,
        "SHA1SU0" => &SHA1SU0,
        "SHA1SU1" => &SHA1SU1,
        // crypto — SHA-512 / SHA-3 / SM3 / SM4
        "SHA512H" => &SHA512H,
        "SHA512H2" => &SHA512H2,
        "SHA512SU0" => &SHA512SU0,
        "SHA512SU1" => &SHA512SU1,
        "EOR3" => &EOR3,
        "BCAX" => &BCAX,
        "RAX1" => &RAX1,
        "XAR" => &XAR,
        "SM3SS1" => &SM3SS1,
        "SM3TT1A" => &SM3TT1A,
        "SM3TT1B" => &SM3TT1B,
        "SM3TT2A" => &SM3TT2A,
        "SM3TT2B" => &SM3TT2B,
        "SM3PARTW1" => &SM3PARTW1,
        "SM3PARTW2" => &SM3PARTW2,
        "SM4E" => &SM4E,
        "SM4EKEY" => &SM4EKEY,
        // NEON integer (per-lane, arrangement-driven)
        "MUL" => &MUL,
        "MLA" => &MLA,
        "MLS" => &MLS,
        "ABS" => &ABS,
        "SMAXP" => &SMAXP,
        "UMAXP" => &UMAXP,
        "SMINP" => &SMINP,
        "UMINP" => &UMINP,
        "SMAX" => &SMAX,
        "UMAX" => &UMAX,
        "SMIN" => &SMIN,
        "UMIN" => &UMIN,
        "SQADD" => &SQADD,
        "SQABS" => &SQABS,
        "SQNEG" => &SQNEG,
        "SUQADD" => &SUQADD,
        "USQADD" => &USQADD,
        "UQADD" => &UQADD,
        "SQSUB" => &SQSUB,
        "UQSUB" => &UQSUB,
        "SHADD" => &SHADD,
        "SHSUB" => &SHSUB,
        "UHSUB" => &UHSUB,
        "UHADD" => &UHADD,
        "SRHADD" => &SRHADD,
        "URHADD" => &URHADD,
        "SRSHR" => &SRSHR,
        "URSHR" => &URSHR,
        "SLI" => &SLI,
        "SRI" => &SRI,
        "SHL" => &SHL,
        "SSRA" => &SSRA,
        "USRA" => &USRA,
        "SRSRA" => &SRSRA,
        "URSRA" => &URSRA,
        "SHRN" => &SHRN,
        "SHRN2" => &SHRN2,
        "RSHRN" => &RSHRN,
        "RSHRN2" => &RSHRN2,
        "SSHR" => &SSHR,
        "USHR" => &USHR,
        "SSHL" => &SSHL,
        "USHL" => &USHL,
        "SRSHL" => &SRSHL,
        "URSHL" => &URSHL,
        "SQSHL" => &SQSHL,
        "UQSHL" => &UQSHL,
        "SQRSHL" => &SQRSHL,
        "UQRSHL" => &UQRSHL,
        "SQSHLU" => &SQSHLU,
        "SQSHRN" => &SQSHRN,
        "SQSHRN2" => &SQSHRN2,
        "UQSHRN" => &UQSHRN,
        "UQSHRN2" => &UQSHRN2,
        "SQRSHRN" => &SQRSHRN,
        "SQRSHRN2" => &SQRSHRN2,
        "UQRSHRN" => &UQRSHRN,
        "UQRSHRN2" => &UQRSHRN2,
        "SQSHRUN" => &SQSHRUN,
        "SQSHRUN2" => &SQSHRUN2,
        "SQRSHRUN" => &SQRSHRUN,
        "SQRSHRUN2" => &SQRSHRUN2,
        "SMADDL" => &SMADDL,
        "UMADDL" => &UMADDL,
        "SMSUBL" => &SMSUBL,
        "UMSUBL" => &UMSUBL,
        "SMNEGL" => &SMNEGL,
        "UMNEGL" => &UMNEGL,
        "SMULH" => &SMULH,
        "UMULH" => &UMULH,
        "CMEQ" => &CMEQ,
        "CMGT" => &CMGT,
        "CMGE" => &CMGE,
        "CMHI" => &CMHI,
        "CMHS" => &CMHS,
        "CMLT" => &CMLT,
        "CMLE" => &CMLE,
        "CMTST" => &CMTST,
        "BSL" => &BSL,
        "BIT" => &BIT,
        "BIF" => &BIF,
        "FMLA" => &FMLA,
        "FMLS" => &FMLS,
        "FABD" => &FABD,
        "FADDP" => &FADDP,
        "ADDV" => &ADDV,
        "SMAXV" => &SMAXV,
        "UMAXV" => &UMAXV,
        "SMINV" => &SMINV,
        "UMINV" => &UMINV,
        // widening / narrowing (+ high-half `…2` forms)
        "SXTL" => &SXTL,
        "UXTL" => &UXTL,
        "SSHLL" => &SSHLL,
        "SHLL" => &SHLL,
        "SHLL2" => &SHLL2,
        "USHLL" => &USHLL,
        "SSHLL2" => &SSHLL2,
        "USHLL2" => &USHLL2,
        "XTN" => &XTN,
        "XTN2" => &XTN2,
        "SXTL2" => &SXTL2,
        "UXTL2" => &UXTL2,
        "UADDLV" => &UADDLV,
        "SADDLV" => &SADDLV,
        "SADDLP" => &SADDLP,
        "UADDLP" => &UADDLP,
        "SADALP" => &SADALP,
        "UADALP" => &UADALP,
        "SADDL" => &SADDL,
        "SABD" => &SABD,
        "UABD" => &UABD,
        "SABA" => &SABA,
        "UABA" => &UABA,
        "SABDL" => &SABDL,
        "UABDL" => &UABDL,
        "SABDL2" => &SABDL2,
        "UABDL2" => &UABDL2,
        "SABAL" => &SABAL,
        "UABAL" => &UABAL,
        "SABAL2" => &SABAL2,
        "UABAL2" => &UABAL2,
        "UADDL" => &UADDL,
        "SSUBL" => &SSUBL,
        "USUBL" => &USUBL,
        "SADDL2" => &SADDL2,
        "UADDL2" => &UADDL2,
        "SSUBL2" => &SSUBL2,
        "USUBL2" => &USUBL2,
        "SADDW" => &SADDW,
        "UADDW" => &UADDW,
        "SSUBW" => &SSUBW,
        "USUBW" => &USUBW,
        "SADDW2" => &SADDW2,
        "UADDW2" => &UADDW2,
        "SSUBW2" => &SSUBW2,
        "USUBW2" => &USUBW2,
        "ADDHN" => &ADDHN,
        "SUBHN" => &SUBHN,
        "RADDHN" => &RADDHN,
        "RSUBHN" => &RSUBHN,
        "ADDHN2" => &ADDHN2,
        "SUBHN2" => &SUBHN2,
        "RADDHN2" => &RADDHN2,
        "RSUBHN2" => &RSUBHN2,
        "SQXTN" => &SQXTN,
        "UQXTN" => &UQXTN,
        "SQXTUN" => &SQXTUN,
        "SQXTN2" => &SQXTN2,
        "UQXTN2" => &UQXTN2,
        "SQXTUN2" => &SQXTUN2,
        "SMLAL" => &SMLAL,
        "UMLAL" => &UMLAL,
        "SMLSL" => &SMLSL,
        "UMLSL" => &UMLSL,
        "SMLAL2" => &SMLAL2,
        "UMLAL2" => &UMLAL2,
        "SMLSL2" => &SMLSL2,
        "UMLSL2" => &UMLSL2,
        "SMULL" => &SMULL,
        "UMULL" => &UMULL,
        "SMULL2" => &SMULL2,
        "UMULL2" => &UMULL2,
        "SQDMULH" => &SQDMULH,
        "SQRDMULH" => &SQRDMULH,
        "SQRDMLAH" => &SQRDMLAH,
        "SQRDMLSH" => &SQRDMLSH,
        "SQDMULL" => &SQDMULL,
        "SQDMULL2" => &SQDMULL2,
        "SQDMLAL" => &SQDMLAL,
        "SQDMLAL2" => &SQDMLAL2,
        "SQDMLSL" => &SQDMLSL,
        "SQDMLSL2" => &SQDMLSL2,
        // permute / reverse
        "REV64" => &REV64,
        "REV32" => &REV32,
        "REV16" => &REV16,
        "ZIP1" => &ZIP1,
        "TRN1" => &TRN1,
        "UZP1" => &UZP1,
        "EXT" => &EXT,
        "TBL" => &TBL,
        "TBX" => &TBX,
        "ADDP" => &ADDP,
        "ZIP2" => &ZIP2,
        "TRN2" => &TRN2,
        "UZP2" => &UZP2,
        // lane-indexed moves + immediate
        "UMOV" => &UMOV,
        "SMOV" => &SMOV,
        "INS" => &INS,
        "DUP" => &DUP,
        "MOVI" => &MOVI,
        "MVNI" => &MVNI,
        "MOVK" => &MOVK,
        "CCMP" => &CCMP,
        "CCMN" => &CCMN,
        "EXTR" => &EXTR,
        "UBFM" => &UBFM,
        "SBFM" => &SBFM,
        "BFM" => &BFM,
        "UBFX" => &UBFX,
        "SBFX" => &SBFX,
        "UBFIZ" => &UBFIZ,
        "SBFIZ" => &SBFIZ,
        "BFI" => &BFI,
        "BFXIL" => &BFXIL,
        _ => super::native_fp::Operation::for_row(mnemonic)?.reference_program(),
    })
}

#[cfg(test)]
mod vm_tests {
    use super::*;
    use crate::arm64::{profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
    use crate::record::{ActionRecorder, ConvertKind, RecordedEventKind, SemanticAction, ValueRef};
    use architectura_core::{
        dispatch, Architecture, BinOp as Bin, BinaryMode, CmpOp, Cond, ControlEffect,
        DecodedImmediate, FlowClass, FpOp, InsnView, LiftCtx, MayFaultPolicy, MemoryAccessClass,
        MemoryEventKind, NoState, OpKind, OpaqueBitWidth, OpaqueInputRole,
        OpaqueRegisterEffectKind, OpaqueRegisterTarget, OpaqueValueRef, OperandView, Pattern,
        RegisterDesc, ReservationAction, SemEntry, SemanticOperandRole, SemanticOperandSite,
        SystemRegisterSelector, TransactionModel, UnOp as Un,
    };

    fn intrinsic_named(action: &SemanticAction, name: &str) -> bool {
        action.intrinsic_name() == Some(name)
    }

    fn intrinsic_name_starts_with(action: &SemanticAction, prefix: &str) -> bool {
        action
            .intrinsic_name()
            .is_some_and(|name| name.starts_with(prefix))
    }

    struct MockInsn {
        ops: Vec<OperandView>,
        pred: Option<Cond>,
    }
    impl InsnView for MockInsn {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.ops[i].clone()
        }
        fn operand_width(&self) -> u16 {
            64
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            4
        }
        fn predicate(&self) -> Option<Cond> {
            self.pred
        }
    }
    fn xreg(num: u32) -> OperandView {
        OperandView::Register(RegisterDesc::physical(num, regmap::ARCH, 64))
    }

    fn sysreg(encoding: u16) -> OperandView {
        OperandView::SystemRegister(
            SystemRegisterSelector::try_new(Architecture::ARM64, u64::from(encoding), 16)
                .expect("test selector fits AArch64's packed encoding"),
        )
    }

    /// `entry` with the program the lifter resolves for its row attached.
    fn resolved(entry: &SemEntry) -> SemEntry {
        match entry.program {
            Some(_) => *entry,
            None => entry.program(program_for(entry.mnemonic).expect("row has a program")),
        }
    }

    fn record(insn: &MockInsn, entry: &SemEntry) -> ActionRecorder {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, insn, &resolved(entry)).expect("valid test semantics");
        }
        rec
    }

    /// `SUBS` through the VM computes carry with ARM's no-borrow (`UGe`) test —
    /// the manifest's polarity knob drives the shared engine from data.
    #[test]
    fn subs_program_uses_inverted_carry_polarity() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            pred: None,
        };
        let entry = *ARM64_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "SUBS")
            .expect("SUBS table row");
        assert!(std::ptr::eq(program_for("SUBS").unwrap(), &SUBS));
        let entry = entry.program(&SUBS);
        let rec = record(&insn, &entry);

        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Compare { op: CmpOp::UGe, .. })),
            "ARM carry is a no-borrow (UGe) test"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, value: ValueRef::Temp(_), .. } if reg.id.cid == regmap::C)),
            "the C flag is written by the flag engine"
        );
    }

    #[test]
    fn integer_division_programs_totalize_architectural_corner_cases() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            pred: None,
        };
        for (mnemonic, program, operation, select_count) in
            [("UDIV", &UDIV, Bin::UDiv, 2), ("SDIV", &SDIV, Bin::SDiv, 4)]
        {
            let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program);
            let verification = program
                .verify_for_insn(&insn, &entry)
                .unwrap_or_else(|error| panic!("{mnemonic} must verify: {error}"));
            assert!(
                verification.obligations.is_empty(),
                "{mnemonic} must discharge backend partial-operation obligations"
            );

            let recording = record(&insn, &entry);
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp { op, .. } if *op == operation
                    ))
                    .count(),
                1
            );
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Select { .. }))
                    .count(),
                select_count
            );
            assert_eq!(writes_reg(&recording, 0), 1);
        }
    }

    #[test]
    fn adc_and_adcs_consume_carry_and_only_s_form_writes_nzcv() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            pred: None,
        };
        for (mnemonic, writes_flags) in [("ADC", false), ("ADCS", true)] {
            let entry = ARM64_SEMANTICS
                .iter()
                .find(|entry| entry.mnemonic == mnemonic)
                .expect("carry arithmetic table row");
            let rec = record(&insn, entry);
            assert!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp {
                            op: Bin::Add,
                            bits: 64,
                            ..
                        }
                    ))
                    .count()
                    >= 2,
                "{mnemonic} performs the base add and carry add"
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    a: ValueRef::Reg(id),
                    to_bits: 64,
                    ..
                } if id.id.cid == regmap::C
            )));
            let flag_writes = rec
                .actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. }
                            if [regmap::N, regmap::Z, regmap::C, regmap::V].contains(&reg.id.cid)
                    )
                })
                .count();
            assert_eq!(flag_writes, if writes_flags { 4 } else { 0 });
        }
    }

    #[test]
    fn sbc_and_ngc_use_inverted_carry_as_borrow_in() {
        for (mnemonic, program, operands, writes_flags) in [
            ("SBC", &SBC, vec![xreg(0), xreg(1), xreg(2)], false),
            ("SBCS", &SBCS, vec![xreg(0), xreg(1), xreg(2)], true),
            ("NGC", &NGC, vec![xreg(0), xreg(2)], false),
            ("NGCS", &NGCS, vec![xreg(0), xreg(2)], true),
        ] {
            let mut entry = *ARM64_SEMANTICS
                .iter()
                .find(|entry| entry.mnemonic == mnemonic)
                .expect("subtract-with-carry table row");
            entry = entry.program(program);
            let rec = record(
                &MockInsn {
                    ops: operands,
                    pred: None,
                },
                &entry,
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: Bin::Xor,
                    a: ValueRef::Reg(id),
                    b: ValueRef::Imm { value: 1, bits: 1 },
                    bits: 1,
                    ..
                } if id.id.cid == regmap::C
            )));
            let flag_writes = rec
                .actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::WriteReg { reg, .. }
                            if [regmap::N, regmap::Z, regmap::C, regmap::V].contains(&reg.id.cid)
                    )
                })
                .count();
            assert_eq!(flag_writes, if writes_flags { 4 } else { 0 });
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }
    }

    #[test]
    fn scalar_cls_and_rev_families_use_exact_compositions() {
        let insn = MockInsn {
            ops: vec![xreg(0), xreg(1)],
            pred: None,
        };

        let cls = record_prog(&insn, "CLS", &CLS);
        for expected in [Bin::AShr, Bin::Xor, Bin::Sub] {
            assert!(cls.actions.iter().any(
                |action| matches!(action, SemanticAction::BinOp { op, bits: 64, .. } if *op == expected)
            ));
        }
        assert!(cls.actions.iter().any(|action| matches!(
            action,
            SemanticAction::UnOp {
                op: architectura_core::UnOp::Clz,
                bits: 64,
                ..
            }
        )));

        let rev = record_prog(&insn, "REV", &REV);
        assert!(rev.actions.iter().any(|action| matches!(
            action,
            SemanticAction::UnOp {
                op: architectura_core::UnOp::Bswap,
                bits: 64,
                ..
            }
        )));

        let rev32 = record_prog(&insn, "REV32", &REV32);
        assert!(rev32.actions.iter().any(|action| matches!(
            action,
            SemanticAction::UnOp {
                op: architectura_core::UnOp::Bswap,
                bits: 64,
                ..
            }
        )));
        assert!(rev32.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp {
                op: Bin::Ror,
                bits: 64,
                ..
            }
        )));

        let rev16 = record_prog(&insn, "REV16", &REV16);
        for expected in [Bin::And, Bin::Shl, Bin::LShr, Bin::Or] {
            assert!(rev16.actions.iter().any(
                |action| matches!(action, SemanticAction::BinOp { op, bits: 64, .. } if *op == expected)
            ));
        }
        for (mnemonic, program) in [
            ("CLS", &CLS),
            ("REV", &REV),
            ("REV32", &REV32),
            ("REV16", &REV16),
        ] {
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }
    }

    fn imm(value: u64, bits: u16) -> OperandView {
        OperandView::Immediate(
            DecodedImmediate::try_from_u64(value, bits).expect("test immediate fits its width"),
        )
    }

    /// Record the micro-op program for `mnemonic` through the VM (via `dispatch`).
    fn record_prog(
        insn: &MockInsn,
        mnemonic: &'static str,
        prog: &'static SemProgram,
    ) -> ActionRecorder {
        let entry =
            SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default()).program(prog);
        record(insn, &entry)
    }

    /// Run a program and return its unified control transfer (for trapping ops, whose
    /// only effect is the returned control transfer, not an emitted action).
    fn run_effect(
        insn: &MockInsn,
        prog: &'static SemProgram,
    ) -> architectura_core::SemanticControl<ValueRef> {
        let entry =
            SemEntry::sem("X", Pattern::Nop, OpKind::None, Default::default()).program(prog);
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut rec,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile,
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura_core::run_program(prog, &mut ctx, insn, &entry)
            .expect("valid control-effect program")
    }

    #[test]
    fn branch_link_and_register_targets_are_explicit() {
        use architectura_core::{
            ControlDestination, ControlLinkValue, ControlTarget, ControlTransferKind,
        };

        let direct = MockInsn {
            ops: vec![imm(0x4000, 64)],
            pred: None,
        };
        let direct_actions = record_prog(&direct, "BL", &BL);
        assert!(direct_actions.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Imm { value: 4, bits: 64 },
                ..
            } if reg.id.cid == regmap::LR
        )));
        let direct_effect = run_effect(&direct, &BL);
        assert_eq!(direct_effect.kind(), ControlTransferKind::Call);
        let direct_call = direct_effect.call().unwrap();
        assert!(matches!(
            direct_call.target().destination(),
            ControlDestination::Target(ControlTarget::Direct(0x4000))
        ));
        assert!(matches!(
            direct_call.continuation().unwrap().target(),
            ControlTarget::Direct(4)
        ));
        assert!(matches!(
            direct_call.link().return_address(),
            ControlLinkValue::Computed(ValueRef::Imm { value: 4, bits: 64 })
        ));

        // The target is captured before X30 is overwritten, including BLR X30.
        let indirect_call = MockInsn {
            ops: vec![xreg(regmap::LR)],
            pred: None,
        };
        let indirect_actions = record_prog(&indirect_call, "BLR", &BLR);
        assert!(indirect_actions.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg {
                reg,
                value: ValueRef::Imm { value: 4, bits: 64 },
                ..
            } if reg.id.cid == regmap::LR
        )));
        let indirect_effect = run_effect(&indirect_call, &BLR);
        assert_eq!(indirect_effect.kind(), ControlTransferKind::Call);
        let call = indirect_effect.call().unwrap();
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id)))
                if id.id.cid == regmap::LR
        ));
        assert!(matches!(
            call.continuation().unwrap().target(),
            ControlTarget::Direct(4)
        ));
        assert!(matches!(
            call.link().return_address(),
            ControlLinkValue::Computed(ValueRef::Imm { value: 4, bits: 64 })
        ));

        let branch = MockInsn {
            ops: vec![xreg(9)],
            pred: None,
        };
        let branch_actions = record_prog(&branch, "BR", &BR);
        assert!(!branch_actions.actions.iter().any(
            |action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::LR)
        ));
        let branch_effect = run_effect(&branch, &BR);
        assert_eq!(branch_effect.kind(), ControlTransferKind::Jump);
        assert!(matches!(
            branch_effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id)))
                if id.id.cid == 9
        ));

        let explicit_ret = MockInsn {
            ops: vec![xreg(17)],
            pred: None,
        };
        let explicit_effect = run_effect(&explicit_ret, &RET);
        assert_eq!(explicit_effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            explicit_effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id)))
                if id.id.cid == 17
        ));

        let implicit_ret = MockInsn {
            ops: vec![],
            pred: None,
        };
        let implicit_effect = run_effect(&implicit_ret, &RET);
        assert_eq!(implicit_effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            implicit_effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(ValueRef::Reg(id)))
                if id.id.cid == regmap::LR
        ));

        for (mnemonic, program) in [("BL", &BL), ("BLR", &BLR), ("BR", &BR), ("RET", &RET)] {
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }
    }

    /// System & barriers: DMB/DSB/ISB consume decoder-supplied barrier metadata;
    /// SVC/HVC/BRK/HLT trap; MRS/MSR retain faithful GPR dataflow around an
    /// opaque system-register access.
    #[test]
    fn system_and_barriers() {
        use architectura_core::{ControlDestination, ControlTransferKind, FenceRequest};
        let none = MockInsn {
            ops: vec![],
            pred: None,
        };
        // A synthetic instruction has no decoder barrier option. The program
        // preserves that as an honest unknown request rather than inventing a
        // target/compiler ordering. End-to-end decode tests below exercise the
        // exact DMB/DSB/ISB requests.
        for (mn, p) in [("DMB", &DMB), ("DSB", &DSB), ("ISB", &ISB)] {
            let rec = record_prog(&none, mn, p);
            assert!(
                rec.actions.iter().any(|a| matches!(
                    a,
                    SemanticAction::Fence {
                        request
                    }
                    if *request == FenceRequest::unknown()
                )),
                "{mn} is a fence"
            );
        }
        // Exception-generating ops return a typed terminal trap with the right kind.
        for (p, name) in [
            (&SVC, "SVC"),
            (&HVC, "HVC"),
            (&SMC, "SMC"),
            (&BRK, "BRK"),
            (&HLT, "HLT"),
        ] {
            let effect = run_effect(&none, p);
            assert_eq!(effect.kind(), ControlTransferKind::Trap, "{name} traps");
            assert!(matches!(
                effect.edges().unwrap().successors()[0].destination(),
                ControlDestination::Trap(trap) if trap.kind().name == name
            ));
        }
        // MRS Xt, sysreg → an opaque read written into Xt (X0).
        let mrs = MockInsn {
            ops: vec![xreg(0), sysreg(0xDA10)],
            pred: None,
        };
        let rec = record_prog(&mrs, "MRS", &MRS);
        assert!(rec.actions.iter().any(|a| intrinsic_named(a, "arm.mrs")));
        let (descriptor, args) = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::Intrinsic {
                    descriptor, args, ..
                } if descriptor.identity.name == "arm.mrs" => Some((descriptor, args)),
                _ => None,
            })
            .expect("MRS records its structured state read");
        assert_eq!(descriptor.inputs[0].role, OpaqueInputRole::StateSelector);
        assert_eq!(
            args[0],
            ValueRef::Imm {
                value: 0xDA10,
                bits: 16
            }
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0)),
            "MRS writes Xt"
        );
        // MSR sysreg, Xt → opaque volatile write of the value operand.
        let msr = MockInsn {
            ops: vec![sysreg(0xDA10), xreg(1)],
            pred: None,
        };
        let rec = record_prog(&msr, "MSR", &MSR);
        assert!(rec.actions.iter().any(|a| intrinsic_named(a, "arm.msr")));
        let (descriptor, args) = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::Intrinsic {
                    descriptor, args, ..
                } if descriptor.identity.name == "arm.msr" => Some((descriptor, args)),
                _ => None,
            })
            .expect("MSR records its structured state write");
        assert_eq!(descriptor.inputs[0].role, OpaqueInputRole::StateSelector);
        assert_eq!(descriptor.inputs[1].role, OpaqueInputRole::Value);
        assert_eq!(
            args[0],
            ValueRef::Imm {
                value: 0xDA10,
                bits: 16
            }
        );

        // PSTATE-immediate writes remain a distinct selector namespace.
        let pstate = MockInsn {
            ops: vec![imm(3, 4), imm(1, 4)],
            pred: None,
        };
        let rec = record_prog(&pstate, "MSR", &MSR);
        assert!(rec
            .actions
            .iter()
            .any(|a| intrinsic_named(a, "arm.msr.pstate")));
    }

    /// LSE atomics: LD-form RMW returns the old value in Rt with the right op;
    /// ST-form has no writeback; SWP=Xchg; CAS returns the old value in Rs.
    #[test]
    fn lse_atomics() {
        use architectura_core::AtomicOp;
        let rmw_op = |r: &ActionRecorder, op: AtomicOp| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::AtomicRmw { op: got, .. } if *got == op))
        };
        let wrote = |r: &ActionRecorder, cid: u32| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
        };
        // LD-form: Rs=X0, Rt=X1, [X5] → AtomicRmw{op}, old → Rt (X1), Rs untouched.
        for (mn, p, op) in [
            ("LDADD", &LDADD, AtomicOp::Add),
            ("LDCLR", &LDCLR, AtomicOp::Clr),
            ("LDEOR", &LDEOR, AtomicOp::Xor),
            ("LDSET", &LDSET, AtomicOp::Or),
            ("LDSMAX", &LDSMAX, AtomicOp::SMax),
            ("LDSMIN", &LDSMIN, AtomicOp::SMin),
            ("LDUMAX", &LDUMAX, AtomicOp::UMax),
            ("LDUMIN", &LDUMIN, AtomicOp::UMin),
            ("SWP", &SWP, AtomicOp::Xchg),
        ] {
            let r = record_prog(
                &MockInsn {
                    ops: vec![xreg(0), xreg(1), mem(5, 64)],
                    pred: None,
                },
                mn,
                p,
            );
            assert!(rmw_op(&r, op) && wrote(&r, 1) && !wrote(&r, 0), "{mn}");
        }
        // ST-form: Rs=X0, [X5] (2-op) → AtomicRmw, no register writeback.
        let st = record_prog(
            &MockInsn {
                ops: vec![xreg(0), mem(5, 64)],
                pred: None,
            },
            "STADD",
            &STADD,
        );
        assert!(rmw_op(&st, AtomicOp::Add) && !wrote(&st, 1) && !wrote(&st, 0));
        // CAS Rs=X0, Rt=X1, [X5] → cmpxchg + old written back to the comparand Rs (X0).
        let cas = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 64)],
                pred: None,
            },
            "CAS",
            &CAS,
        );
        assert!(cas
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::AtomicCmpxchg { .. })));
        assert!(wrote(&cas, 0), "CAS writes the old value back to Rs (X0)");

        // Byte/half forms operate on exactly one/two bytes. The register input is
        // narrowed before the event and the old memory value is zero-extended on
        // its way back to the architectural register.
        for access_bits in [8, 16] {
            let rmw = record_prog(
                &MockInsn {
                    ops: vec![xreg(0), xreg(1), mem(5, access_bits)],
                    pred: None,
                },
                "LDADD",
                &LDADD,
            );
            assert!(rmw.actions.iter().any(|action| matches!(
                action,
                SemanticAction::AtomicRmw { event, .. }
                    if event.request().data_width_bits == access_bits
            )));
            assert!(rmw.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Trunc,
                    to_bits,
                    ..
                } if *to_bits == access_bits
            )));
            assert!(rmw.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    to_bits: 64,
                    ..
                }
            )));

            let cas = record_prog(
                &MockInsn {
                    ops: vec![xreg(0), xreg(1), mem(5, access_bits)],
                    pred: None,
                },
                "CAS",
                &CAS,
            );
            assert!(cas.actions.iter().any(|action| matches!(
                action,
                SemanticAction::AtomicCmpxchg { event, .. }
                    if event.request().data_width_bits == access_bits
            )));
            assert_eq!(
                cas.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits,
                            ..
                        } if *to_bits == access_bits
                    ))
                    .count(),
                2,
                "CAS narrows both compare and replacement operands"
            );
            assert!(cas.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    to_bits: 64,
                    ..
                }
            )));
        }
    }

    /// PMULL/PMULL2 — the GF(2) carry-less multiply-long: one program, two shapes.
    /// Crypto (.1Q←.1D, esize 64) = 1 element × 64 partial products; poly (.8H←.8B,
    /// esize 8) = 8 elements × 8 — both 64 accumulate-XORs.
    #[test]
    fn neon_pmull_carryless_multiply() {
        use architectura_core::BinOp;
        let xors = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Xor, .. }))
                .count()
        };
        let zexts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        SemanticAction::Convert {
                            kind: ConvertKind::Zext,
                            ..
                        }
                    )
                })
                .count()
        };
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        // Crypto: PMULL Vd.1Q, Vn.1D, Vm.1D → shape = dest .1Q = (128, 1).
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (128, 1),
            },
            "PMULL",
            &PMULL,
        );
        assert_eq!(
            xors(&rec),
            64,
            "crypto PMULL folds 64 GF(2) partial products"
        );
        assert_eq!(zexts(&rec), 2);
        assert_eq!(inserts(&rec), 1);
        assert_eq!(writes_reg(&rec, 0), 1);
        // Poly: PMULL Vd.8H, Vn.8B, Vm.8B → shape = dest .8H = (16, 8). Sources are
        // full 128-bit V regs (`.8B` = the low-8-byte arrangement, not the reg width).
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (16, 8),
            },
            "PMULL",
            &PMULL,
        );
        assert_eq!(
            xors(&rec),
            64,
            "poly PMULL: 8 lanes × 8 = 64 partial products"
        );
        assert_eq!(zexts(&rec), 16);
        assert_eq!(inserts(&rec), 8);
        // PMULL2 crypto reads the HIGH half, identical op structure.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (128, 1),
            },
            "PMULL2",
            &PMULL2,
        );
        assert_eq!(xors(&rec), 64);
        assert_eq!(writes_reg(&rec, 0), 1);
    }

    /// AES single-round ops: AESE/AESD apply 16 S-box lookups (SubBytes) over the
    /// pre-XORed state and write Vd once; AESMC/AESIMC do MixColumns with no S-box.
    #[test]
    fn crypto_aes_single_round() {
        use architectura_core::BinOp;
        let luts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Lut { .. }))
                .count()
        };
        let xors = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Xor, .. }))
                .count()
        };

        // AESE Vd, Vn — Vd is op0 (r/w), Vn is op1.
        let vv = || vec![vreg(0, 128), vreg(1, 128)];
        let rec = record_vec(
            &VecMock {
                ops: vv(),
                shape: (8, 16),
            },
            "AESE",
            &AESE,
        );
        assert_eq!(luts(&rec), 16, "AESE runs SubBytes on all 16 bytes");
        assert!(
            xors(&rec) >= 1,
            "AESE does AddRoundKey (Vd EOR Vn) up front"
        );
        assert_eq!(writes_reg(&rec, 0), 1, "AESE writes Vd once");

        let rec = record_vec(
            &VecMock {
                ops: vv(),
                shape: (8, 16),
            },
            "AESD",
            &AESD,
        );
        assert_eq!(luts(&rec), 16, "AESD runs InvSubBytes on all 16 bytes");
        assert_eq!(writes_reg(&rec, 0), 1, "AESD writes Vd once");

        // AESMC/AESIMC — MixColumns, no S-box; op0=Vd(w), op1=Vn(r).
        let rec = record_vec(
            &VecMock {
                ops: vv(),
                shape: (8, 16),
            },
            "AESMC",
            &AESMC,
        );
        assert_eq!(luts(&rec), 0, "AESMC has no S-box");
        assert_eq!(writes_reg(&rec, 0), 1, "AESMC writes Vd once");
        assert!(xors(&rec) >= 16, "AESMC MixColumns XORs each output byte");

        let rec = record_vec(
            &VecMock {
                ops: vv(),
                shape: (8, 16),
            },
            "AESIMC",
            &AESIMC,
        );
        assert_eq!(luts(&rec), 0, "AESIMC has no S-box");
        assert_eq!(writes_reg(&rec, 0), 1, "AESIMC writes Vd once");
    }

    /// SHA-256: SU0/SU1 (schedule) use σ0/σ1 Ror math; H/H2 (round) accumulate the
    /// T1/T2 chain via many Adds. All write the destination V register once, and
    /// use little-endian word lanes (word i ≡ lane i, direct extracts).
    #[test]
    fn sha256_programs_shape() {
        use architectura_core::BinOp;
        let count = |rec: &ActionRecorder, want: BinOp| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op, .. } if *op == want))
                .count()
        };

        // SHA256SU0 Vd, Vn — 2 vec operands; σ0 uses Ror; writes dest once.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (32, 4),
            },
            "SHA256SU0",
            &SHA256SU0,
        );
        assert!(count(&rec, BinOp::Ror) >= 1, "SHA256SU0 σ0 uses Ror");
        assert_eq!(writes_reg(&rec, 0), 1);

        // SHA256H / H2 / SU1 have 3 vector operands and still write the dest.
        let h3 = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        let rec = record_vec(
            &VecMock {
                ops: h3(),
                shape: (32, 4),
            },
            "SHA256H",
            &SHA256H,
        );
        assert!(
            count(&rec, BinOp::Add) >= 8,
            "SHA256H accumulates T1/T2 across 4 rounds"
        );
        assert_eq!(writes_reg(&rec, 0), 1);
        let rec = record_vec(
            &VecMock {
                ops: h3(),
                shape: (32, 4),
            },
            "SHA256H2",
            &SHA256H2,
        );
        assert!(
            count(&rec, BinOp::Add) >= 8,
            "SHA256H2 recomputes T1 across 4 rounds"
        );
        assert_eq!(writes_reg(&rec, 0), 1);
        let rec = record_vec(
            &VecMock {
                ops: h3(),
                shape: (32, 4),
            },
            "SHA256SU1",
            &SHA256SU1,
        );
        assert!(count(&rec, BinOp::Ror) >= 1, "SHA256SU1 σ1 uses Ror");
        assert_eq!(writes_reg(&rec, 0), 1);
    }

    /// SHA-1 hash-update (C/P/M) and schedule (H/SU0/SU1) ops. Little-endian word
    /// lanes (a=lane0 … d=lane3); the exact Add/Rol/Xor/And counts pin the f-function.
    #[test]
    fn sha1_programs_structural() {
        use architectura_core::BinOp;
        let count = |r: &ActionRecorder, op: BinOp| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: o, .. } if *o == op))
                .count()
        };

        // SHA1C Qd, Sn, Vm.4S: 4 rounds × 3 Adds = 12; 4 rounds × 2 Rol = 8; one write.
        let ops = || vec![vreg(0, 128), vreg(1, 32), vreg(2, 128)];
        let rec = record_vec(
            &VecMock {
                ops: ops(),
                shape: (32, 4),
            },
            "SHA1C",
            &SHA1C,
        );
        assert_eq!(count(&rec, BinOp::Add), 12, "SHA1C: 3 adds/round × 4");
        assert_eq!(
            count(&rec, BinOp::Rol),
            8,
            "SHA1C: ROL(a,5)+ROL(b,30) per round"
        );
        assert_eq!(writes_reg(&rec, 0), 1);
        // f = cho: (c^d) then (b&·) then (^d) → 2 Xor + 1 And per round.
        assert_eq!(count(&rec, BinOp::Xor), 8);
        assert_eq!(count(&rec, BinOp::And), 4);

        // SHA1P par: b^c^d = 2 Xor/round → 8, no And.
        let rec = record_vec(
            &VecMock {
                ops: ops(),
                shape: (32, 4),
            },
            "SHA1P",
            &SHA1P,
        );
        assert_eq!(count(&rec, BinOp::Xor), 8);
        assert_eq!(count(&rec, BinOp::And), 0);
        // SHA1M maj: (b&c)|((b|c)&d) = 2 And/round → 8.
        let rec = record_vec(
            &VecMock {
                ops: ops(),
                shape: (32, 4),
            },
            "SHA1M",
            &SHA1M,
        );
        assert_eq!(count(&rec, BinOp::And), 8);

        // SHA1H Sd, Sn: exactly one Rol, one write.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 32), vreg(1, 32)],
                shape: (32, 1),
            },
            "SHA1H",
            &SHA1H,
        );
        assert_eq!(count(&rec, BinOp::Rol), 1);
        assert_eq!(writes_reg(&rec, 0), 1);

        // SHA1SU0: 8 Xor (2 per lane × 4), one write.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 4),
            },
            "SHA1SU0",
            &SHA1SU0,
        );
        assert_eq!(count(&rec, BinOp::Xor), 8);
        assert_eq!(writes_reg(&rec, 0), 1);

        // SHA1SU1: 4 Rol (one per lane), 4 Xor, one write.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (32, 4),
            },
            "SHA1SU1",
            &SHA1SU1,
        );
        assert_eq!(count(&rec, BinOp::Rol), 4);
        assert_eq!(count(&rec, BinOp::Xor), 4);
        assert_eq!(writes_reg(&rec, 0), 1);
    }

    #[test]
    fn extr_zero_rotate_selects_rm() {
        // `EXTR Rd, Rn, Rm, #0` == `MOV Rd, Rm`: the `OperandImmZero` static branch
        // must collapse to a bare copy: no shift or merge, one destination write.
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), xreg(2), imm(0, 6)],
                pred: None,
            },
            "EXTR",
            &EXTR,
        );
        assert!(!rec
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::BinOp { .. })));
        assert_eq!(writes_reg(&rec, 0), 1);
    }

    /// The bitfield aliases use direct per-alias formulas (not the general `UBFM`),
    /// so they are checked structurally: one destination write, and the operations
    /// characteristic of each alias appear in the recorded stream.
    #[test]
    fn bitfield_programs_are_structurally_sound() {
        use architectura_core::BinOp;
        let ops = || vec![xreg(0), xreg(1), imm(4, 6), imm(8, 6)];
        let writes_dst = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0))
                .count()
        };
        let has_binop = |rec: &ActionRecorder, want: BinOp| {
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op, .. } if *op == want))
        };
        for (mn, prog, extra) in [
            ("UBFX", &UBFX, BinOp::LShr),
            ("SBFX", &SBFX, BinOp::AShr), // sign extension
            ("UBFIZ", &UBFIZ, BinOp::Shl),
            ("SBFIZ", &SBFIZ, BinOp::AShr),
            ("BFI", &BFI, BinOp::Or), // merge into destination
            ("BFXIL", &BFXIL, BinOp::Or),
        ] {
            let insn = MockInsn {
                ops: ops(),
                pred: None,
            };
            let rec = record_prog(&insn, mn, prog);
            assert_eq!(
                writes_dst(&rec),
                1,
                "{mn} writes its destination exactly once"
            );
            assert!(has_binop(&rec, extra), "{mn} must emit a {extra:?}");
        }
    }

    fn vreg(num: u32, bits: u16) -> OperandView {
        OperandView::Register(RegisterDesc::physical(num, regmap::ARCH, bits))
    }

    fn writes_reg(rec: &ActionRecorder, cid: u32) -> usize {
        rec.actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
            .count()
    }
    fn has_intrinsic(rec: &ActionRecorder, want: &str) -> bool {
        rec.actions.iter().any(|a| intrinsic_named(a, want))
    }

    /// The scalar FP arithmetic (`FADD`…`FMAX`) each lower to a single typed
    /// `FpBinOp` with the correct opcode and one destination write.
    #[test]
    fn fp_binops_lower_to_typed_fpbinop() {
        use architectura_core::FpOp;
        let ops = || vec![vreg(0, 64), vreg(1, 64), vreg(2, 64)];
        for (mn, prog, op) in [
            ("FADD", &FADD, FpOp::Add),
            ("FSUB", &FSUB, FpOp::Sub),
            ("FMUL", &FMUL, FpOp::Mul),
            ("FMULX", &FMULX, FpOp::MulX),
            ("FDIV", &FDIV, FpOp::Div),
        ] {
            let insn = MockInsn {
                ops: ops(),
                pred: None,
            };
            let rec = record_prog(&insn, mn, prog);
            assert!(
                rec.actions
                    .iter()
                    .any(|a| matches!(a, SemanticAction::FpBinOp { op: got, .. } if *got == op)),
                "{mn} must emit FpBinOp({op:?})"
            );
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes its destination once");
        }
    }

    /// FP unary, conversion, and FMA families lower to the expected named ops
    /// (the recorder renders them as intrinsics) and write the destination once.
    #[test]
    fn fp_unary_convert_fma_lower_correctly() {
        // (mnemonic, program, intrinsic, source-operand shape)
        let s = || vreg(1, 32); // 32-bit source where width matters
        let cases: &[(&'static str, &SemProgram, &str, Vec<OperandView>)] = &[
            ("FSQRT", &FSQRT, "fp.sqrt", vec![vreg(0, 64), vreg(1, 64)]),
            (
                "FRINTN",
                &FRINTN,
                "aarch64.frintn.effects",
                vec![vreg(0, 64), vreg(1, 64)],
            ),
            ("FCVT", &FCVT, "fp.convert", vec![vreg(0, 64), s()]),
            (
                "SCVTF",
                &SCVTF,
                "sint.to_fp",
                vec![vreg(0, 64), vreg(1, 32)],
            ),
            (
                "UCVTF",
                &UCVTF,
                "uint.to_fp",
                vec![vreg(0, 64), vreg(1, 32)],
            ),
            (
                "FCVTZS",
                &FCVTZS,
                "fp.to_sint.rtz",
                vec![vreg(0, 32), vreg(1, 64)],
            ),
            (
                "FCVTZU",
                &FCVTZU,
                "fp.to_uint.rtz",
                vec![vreg(0, 32), vreg(1, 64)],
            ),
            (
                "FMADD",
                &FMADD,
                "fp.fma",
                vec![vreg(0, 64), vreg(1, 64), vreg(2, 64), vreg(3, 64)],
            ),
            (
                "FMSUB",
                &FMSUB,
                "fp.fma",
                vec![vreg(0, 64), vreg(1, 64), vreg(2, 64), vreg(3, 64)],
            ),
            (
                "FNMADD",
                &FNMADD,
                "fp.fma",
                vec![vreg(0, 64), vreg(1, 64), vreg(2, 64), vreg(3, 64)],
            ),
            (
                "FNMSUB",
                &FNMSUB,
                "fp.fma",
                vec![vreg(0, 64), vreg(1, 64), vreg(2, 64), vreg(3, 64)],
            ),
        ];
        for (mn, prog, intrin, ops) in cases {
            let insn = MockInsn {
                ops: ops.clone(),
                pred: None,
            };
            let rec = record_prog(&insn, mn, prog);
            assert!(has_intrinsic(&rec, intrin), "{mn} must emit `{intrin}`");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes its destination once");
        }
        // The negating FMA variants must pre-negate an operand.
        for (mn, prog) in [("FMSUB", &FMSUB), ("FNMADD", &FNMADD), ("FNMSUB", &FNMSUB)] {
            let insn = MockInsn {
                ops: vec![vreg(0, 64), vreg(1, 64), vreg(2, 64), vreg(3, 64)],
                pred: None,
            };
            let rec = record_prog(&insn, mn, prog);
            assert!(has_intrinsic(&rec, "fp.neg"), "{mn} pre-negates via fp.neg");
        }
    }

    /// `FCMP` sets all four NZCV flags from an IEEE compare and writes no GP
    /// destination — N=lt, Z=eq, C=!lt, V=unordered (each derived from an
    /// integer ordering of IEEE encodings after architectural input flushing).
    #[test]
    fn fcmp_sets_nzcv_from_ieee_compare() {
        let insn = MockInsn {
            ops: vec![vreg(0, 64), vreg(1, 64)],
            pred: None,
        };
        let rec = record_prog(&insn, "FCMP", &FCMP);
        for (name, cid) in [
            ("N", regmap::N),
            ("Z", regmap::Z),
            ("C", regmap::C),
            ("V", regmap::V),
        ] {
            assert_eq!(writes_reg(&rec, cid), 1, "FCMP writes the {name} flag once");
        }
        for pred in ["fp.cmp.olt", "fp.cmp.oeq", "fp.cmp.uno"] {
            assert!(
                !has_intrinsic(&rec, pred),
                "FCMP replaces {pred} with an integer graph"
            );
        }
        assert!(has_intrinsic(&rec, "aarch64.fcmp.quiet.effects"));

        let signaling = record_prog(&insn, "FCMPE", &FCMPE);
        assert!(has_intrinsic(&signaling, "aarch64.fcmpe.signaling.effects"));
        assert!(!has_intrinsic(&signaling, "aarch64.fcmp.quiet.effects"));
    }

    #[test]
    fn frint_modes_and_exact_effects_are_distinct() {
        let scalar = MockInsn {
            ops: vec![vreg(0, 64), vreg(1, 64)],
            pred: None,
        };
        for (mnemonic, program, marker) in [
            ("FRINTN", &FRINTN, "aarch64.frintn.effects"),
            ("FRINTA", &FRINTA, "aarch64.frinta.effects"),
            ("FRINTP", &FRINTP, "aarch64.frintp.effects"),
            ("FRINTM", &FRINTM, "aarch64.frintm.effects"),
            ("FRINTZ", &FRINTZ, "aarch64.frintz.effects"),
            ("FRINTI", &FRINTI, "aarch64.frinti.effects"),
            ("FRINTX", &FRINTX, "aarch64.frintx.exact.effects"),
        ] {
            let recording = record_prog(&scalar, mnemonic, program);
            assert!(has_intrinsic(&recording, "aarch64.fp.round.controls"));
            assert!(!recording
                .actions
                .iter()
                .any(|a| intrinsic_name_starts_with(a, "fp.")));
            let descriptor = recording
                .actions
                .iter()
                .filter_map(SemanticAction::intrinsic_descriptor)
                .find(|d| d.identity.name == marker)
                .unwrap();
            assert_eq!(descriptor.identity.revision, 1);
            assert_eq!(descriptor.inputs.len(), 2);
            assert!(descriptor.outputs.is_empty());
        }

        for (mnemonic, program, intrinsic) in [
            ("FRINT32X", &FRINT32X, "aarch64.frint32x.effects"),
            ("FRINT32Z", &FRINT32Z, "aarch64.frint32z.effects"),
            ("FRINT64X", &FRINT64X, "aarch64.frint64x.effects"),
            ("FRINT64Z", &FRINT64Z, "aarch64.frint64z.effects"),
        ] {
            let recording = record_prog(&scalar, mnemonic, program);
            let descriptor = recording
                .actions
                .iter()
                .filter_map(SemanticAction::intrinsic_descriptor)
                .find(|descriptor| descriptor.identity.name == intrinsic)
                .expect("range-constrained FRINT primitive");
            assert!(descriptor.outputs.is_empty());
            assert_eq!(descriptor.identity.revision, 1);
            assert_eq!(descriptor.inputs.len(), 2);
            assert!(has_intrinsic(&recording, "aarch64.fp.round.controls"));
            assert_eq!(writes_reg(&recording, 0), 1);
        }

        let vector = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (32, 4),
        };
        for (mnemonic, program, marker) in [
            ("FRINTI", &FRINTI, "aarch64.frinti.effects"),
            ("FRINTX", &FRINTX, "aarch64.frintx.exact.effects"),
        ] {
            let recording = record_vec(&vector, mnemonic, program);
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, "aarch64.fp.round.controls"))
                    .count(),
                1
            );
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, marker))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn fpcr_rounding_sources_are_explicit_program_effects() {
        use architectura_core::{
            infer_program_effects, ProgramRegisterEffectKind, ProgramRegisterTarget,
        };

        for (mnemonic, program) in [
            ("FRINTI", &FRINTI),
            ("FRINTX", &FRINTX),
            ("FCVT", &FCVT),
            ("SCVTF", &SCVTF),
            ("UCVTF", &UCVTF),
        ] {
            let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program);
            let effects = infer_program_effects(program, &entry).expect("valid FP program");
            assert!(
                effects.register_effects.iter().any(|effect| {
                    (matches!(effect.target,
                        ProgramRegisterTarget::Storage(id) if id == regmap::REG_FPCR.id)
                        || matches!(effect.target,
                        ProgramRegisterTarget::Slice(reg) if reg.id == regmap::REG_FPCR.id))
                        && effect.kind == ProgramRegisterEffectKind::Read
                }),
                "{mnemonic} must declare FPCR as its rounding input"
            );
            assert!(!effects.register_effects.iter().any(|effect| matches!(
                effect.target,
                ProgramRegisterTarget::AllArchitecturalState
            )));
        }
    }

    #[test]
    fn directed_fcvt_families_carry_exact_static_modes() {
        let scalar = MockInsn {
            ops: vec![vreg(0, 64), vreg(1, 64)],
            pred: None,
        };
        for (mnemonic, program, intrinsic) in [
            ("FCVTAS", &FCVTAS, "fp.to_sint.rna"),
            ("FCVTAU", &FCVTAU, "fp.to_uint.rna"),
            ("FCVTNS", &FCVTNS, "fp.to_sint.rne"),
            ("FCVTNU", &FCVTNU, "fp.to_uint.rne"),
            ("FCVTMS", &FCVTMS, "fp.to_sint.rtn"),
            ("FCVTMU", &FCVTMU, "fp.to_uint.rtn"),
            ("FCVTPS", &FCVTPS, "fp.to_sint.rtp"),
            ("FCVTPU", &FCVTPU, "fp.to_uint.rtp"),
            ("FCVTZS", &FCVTZS, "fp.to_sint.rtz"),
            ("FCVTZU", &FCVTZU, "fp.to_uint.rtz"),
        ] {
            let recording = record_prog(&scalar, mnemonic, program);
            assert!(
                has_intrinsic(&recording, intrinsic),
                "{mnemonic} must use {intrinsic}"
            );
            assert_eq!(writes_reg(&recording, 0), 1);
        }

        let vector = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (32, 4),
        };
        let recording = record_vec(&vector, "FCVTAS", &FCVTAS);
        assert_eq!(
            recording
                .actions
                .iter()
                .filter(|action| intrinsic_named(action, "fp.to_sint.rna"))
                .count(),
            4
        );
    }

    #[test]
    fn scalar_fixed_point_converts_lower_to_concrete_fp_ops_and_effects() {
        struct SizedMock {
            ops: Vec<OperandView>,
            width: u16,
        }
        impl InsnView for SizedMock {
            fn operand_count(&self) -> usize {
                self.ops.len()
            }
            fn operand(&self, i: usize) -> OperandView {
                self.ops[i].clone()
            }
            fn operand_width(&self) -> u16 {
                self.width
            }
            fn flow_control(&self) -> FlowClass {
                FlowClass::Sequential
            }
            fn byte_len(&self) -> usize {
                4
            }
            fn address(&self) -> u64 {
                0
            }
            fn next_address(&self) -> u64 {
                4
            }
        }
        let record_sized = |insn: &SizedMock, mnemonic: &'static str, program: &SemProgram| {
            let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default());
            let mut rec = ActionRecorder::new();
            let mut state = NoState;
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: profile_of(A64).unwrap(),
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura_core::run_program(program, &mut ctx, insn, &entry)
                .expect("fixed-point program runs");
            rec
        };

        for (mnemonic, program, fp_op, effects_name, dst_bits, src_bits, fbits) in [
            (
                "SCVTF",
                &SCVTF,
                "sint.to_fp",
                "aarch64.scvtf.effects",
                32,
                32,
                8,
            ),
            (
                "UCVTF",
                &UCVTF,
                "uint.to_fp",
                "aarch64.ucvtf.effects",
                64,
                64,
                16,
            ),
            (
                "FCVTZS",
                &FCVTZS,
                "fp.to_sint.rtz",
                "aarch64.fcvtzs.effects",
                32,
                32,
                7,
            ),
            (
                "FCVTZU",
                &FCVTZU,
                "fp.to_uint.rtz",
                "aarch64.fcvtzu.effects",
                64,
                64,
                32,
            ),
        ] {
            let instruction = SizedMock {
                ops: vec![vreg(0, dst_bits), vreg(1, src_bits), imm(fbits, 6)],
                width: dst_bits,
            };
            let recording = record_sized(&instruction, mnemonic, program);
            assert!(
                has_intrinsic(&recording, fp_op),
                "{mnemonic} must emit concrete {fp_op}"
            );
            let descriptor = recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Intrinsic { descriptor, .. }
                        if descriptor.identity.name == effects_name =>
                    {
                        Some(descriptor)
                    }
                    _ => None,
                })
                .expect("zero-output FP effects boundary");
            assert!(
                descriptor.outputs.is_empty(),
                "{mnemonic} fixed-point boundary must not hide value dataflow"
            );
            assert!(
                !recording.actions.iter().any(|action| {
                    action
                        .intrinsic_name()
                        .is_some_and(|name| name.ends_with(".fixed"))
                }),
                "{mnemonic} must not emit an opaque value-producing .fixed boundary"
            );
            assert_eq!(writes_reg(&recording, 0), 1);
        }

        // Half-precision int->FP fixed-point emits a zero-output revision-1 trace boundary.
        for (mnemonic, program, effects_name) in [
            ("SCVTF", &SCVTF, "aarch64.scvtf.fixed.effects"),
            ("UCVTF", &UCVTF, "aarch64.ucvtf.fixed.effects"),
        ] {
            let instruction = SizedMock {
                ops: vec![vreg(0, 16), vreg(1, 32), imm(8, 6)],
                width: 16,
            };
            let recording = record_sized(&instruction, mnemonic, program);
            let descriptor = recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Intrinsic { descriptor, .. }
                        if descriptor.identity.name == effects_name =>
                    {
                        Some(descriptor)
                    }
                    _ => None,
                })
                .expect("FP16 fixed-point effects boundary");
            assert_eq!(descriptor.identity.revision, 1);
            assert!(descriptor.outputs.is_empty());
            assert_eq!(writes_reg(&recording, 0), 1);
        }
    }

    #[test]
    fn fccmp_selects_compare_or_immediate_flags_and_keeps_signal_mode() {
        let instruction = MockInsn {
            ops: vec![vreg(0, 64), vreg(1, 64), imm(0b1010, 4)],
            pred: Some(Cond::Ne),
        };
        for (mnemonic, program, marker) in [
            ("FCCMP", &FCCMP, "aarch64.fccmp.quiet.effects"),
            ("FCCMPE", &FCCMPE, "aarch64.fccmpe.signaling.effects"),
        ] {
            let recording = record_prog(&instruction, mnemonic, program);
            assert!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Select { .. }))
                    .count()
                    >= 4,
                "{mnemonic} selects each NZCV bit and input flushing"
            );
            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                assert_eq!(writes_reg(&recording, cid), 1);
            }
            let descriptor = recording
                .actions
                .iter()
                .find_map(|action| {
                    action
                        .intrinsic_descriptor()
                        .filter(|descriptor| descriptor.identity.name == marker)
                })
                .expect("conditional comparison marker");
            assert_eq!(descriptor.inputs[0].role, OpaqueInputRole::Predicate);
            assert!(descriptor.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPCR)
                    && effect.effect == OpaqueRegisterEffectKind::Read
            }));
            assert!(descriptor.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPSR)
                    && effect.effect == OpaqueRegisterEffectKind::ConservativeClobber
            }));
            assert!(!descriptor.registers.iter().any(|effect| matches!(
                effect.target,
                OpaqueRegisterTarget::AllArchitecturalState
            )));
        }
    }

    #[test]
    fn fjcvtzs_has_explicit_values_and_exact_nzcv_writes() {
        let instruction = MockInsn {
            ops: vec![vreg(0, 32), vreg(1, 64)],
            pred: None,
        };
        let recording = record_prog(&instruction, "FJCVTZS", &FJCVTZS);
        let opaque = recording
            .actions
            .iter()
            .filter_map(|action| {
                action
                    .intrinsic_descriptor()
                    .filter(|descriptor| descriptor.identity.name == "aarch64.fjcvtzs.effects")
            })
            .collect::<Vec<_>>();
        assert_eq!(opaque.len(), 1, "one guest exception boundary");
        assert_eq!(opaque[0].identity.revision, 1);
        assert_eq!(opaque[0].inputs.len(), 2);
        assert!(opaque[0].outputs.is_empty());
        assert_eq!(writes_reg(&recording, 0), 1);
        for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
            assert_eq!(writes_reg(&recording, cid), 1);
        }
    }

    fn mem(base: u32, size_bits: u16) -> OperandView {
        OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(base, regmap::ARCH, 64),
            size_bits,
        ))
    }
    fn count<F: Fn(&SemanticAction) -> bool>(rec: &ActionRecorder, f: F) -> usize {
        rec.actions.iter().filter(|a| f(a)).count()
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn narrow_simd_loads_define_each_complete_vector_destination() {
        use crate::arm64::decode::{sem_index, FarmInsn};

        for (word, destinations) in [
            (0x3d40_0c20_u32, &[0][..]), // LDR B0, [X1, #3]
            (0x7d40_0822, &[2][..]),     // LDR H2, [X1, #4]
            (0xbc63_5820, &[0][..]),     // LDR S0, [X1, W3, UXTW #2]
            (0xfc63_f822, &[2][..]),     // LDR D2, [X1, X3, SXTX #3]
            (0x3c5f_9020, &[0][..]),     // LDUR B0, [X1, #-7]
            (0x7c5f_b022, &[2][..]),     // LDUR H2, [X1, #-5]
            (0xbc5f_d020, &[0][..]),     // LDUR S0, [X1, #-3]
            (0xfc40_3022, &[2][..]),     // LDUR D2, [X1, #3]
            (0x2cc1_0820, &[0, 2][..]),  // LDP S0, S2, [X1], #8
            (0x6cff_0820, &[0, 2][..]),  // LDP D0, D2, [X1], #-16
            (0x2c41_0820, &[0, 2][..]),  // LDNP S0, S2, [X1, #8]
            (0x6c41_0820, &[0, 2][..]),  // LDNP D0, D2, [X1, #16]
        ] {
            let bytes = word.to_le_bytes();
            let instruction =
                farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
            let decoded = FarmInsn::try_from(instruction).unwrap();
            let entry =
                &ARM64_SEMANTICS[usize::from(sem_index(decoded.instruction()).unwrap().get())];
            let recording = record_dyn(&decoded, entry);
            let zero_extended_values: Vec<_> = recording
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Convert {
                        dst,
                        kind: ConvertKind::Zext,
                        to_bits: 128,
                        ..
                    } => Some(ValueRef::Temp(*dst)),
                    _ => None,
                })
                .collect();
            for dest in destinations {
                let writes: Vec<_> = recording
                    .actions
                    .iter()
                    .filter_map(|action| match action {
                        SemanticAction::WriteReg { reg, value, .. }
                            if reg.id.cid == regmap::VEC_BASE + dest =>
                        {
                            Some((reg.bits, zero_extended_values.contains(value)))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(writes, [(128, true)], "{word:08x}, V{dest}");
            }
        }
    }

    /// The load/store-exclusive and acquire/release forms lower to the dedicated
    /// atomic/ordered micro-ops (not plain loads), and pair loads/stores issue two
    /// accesses one register-width apart.
    #[test]
    fn load_store_forms_lower_correctly() {
        use architectura_core::MemoryOrdering;
        // LDXR Rt, [Xn]
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), mem(5, 64)],
                pred: None,
            },
            "LDXR",
            &LDXR,
        );
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::LoadExcl { .. })),
            1,
            "LDXR is exclusive"
        );
        let load_reservation = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::LoadExcl { event, .. } => {
                    assert_eq!(event.request().ordering, MemoryOrdering::Relaxed);
                    match event.request().reservation {
                        ReservationAction::Establish(id) => Some(id),
                        other => panic!("LDXR must establish a reservation, got {other:?}"),
                    }
                }
                _ => None,
            })
            .expect("LDXR event is present");
        assert_eq!(writes_reg(&rec, 0), 1);

        // STXR Ws, Rt, [Xn]
        let rec = record_prog(
            &MockInsn {
                ops: vec![
                    OperandView::Register(RegisterDesc::physical(0, regmap::ARCH, 32)),
                    xreg(1),
                    mem(5, 64),
                ],
                pred: None,
            },
            "STXR",
            &STXR,
        );
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::StoreExcl { .. })),
            1,
            "STXR is exclusive"
        );
        let store_reservation = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::StoreExcl { event, .. } => {
                    assert_eq!(event.request().ordering, MemoryOrdering::Relaxed);
                    match event.request().reservation {
                        ReservationAction::TestAndClear(id) => Some(id),
                        other => panic!("STXR must test and clear a reservation, got {other:?}"),
                    }
                }
                _ => None,
            })
            .expect("STXR event is present");
        assert_eq!(
            load_reservation, store_reservation,
            "LDXR and STXR address the same architectural reservation monitor"
        );
        assert_eq!(writes_reg(&rec, 0), 1, "STXR writes the status register");

        // LDAR / STLR attach ordering to the access itself.
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), mem(5, 64)],
                pred: None,
            },
            "LDAR",
            &LDAR,
        );
        assert_eq!(count(&rec, |a| matches!(a, SemanticAction::Load { .. })), 1);
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::Load { request, .. }
                if request.ordering == MemoryOrdering::Acquire
        )));
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::Fence { .. })),
            0
        );
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), mem(5, 64)],
                pred: None,
            },
            "STLR",
            &STLR,
        );
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::Store { .. })),
            1
        );
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::Store { request, .. }
                if request.ordering == MemoryOrdering::Release
        )));
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::Fence { .. })),
            0
        );

        // LDP/LDNP and STP/STNP: one compound request, both destinations written / both
        // sources stored. The non-temporal forms share the architectural
        // dataflow; their allocation hint is intentionally not an observable.
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 64)],
                pred: None,
            },
            "LDP",
            &LDP,
        );
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::Load { .. })),
            1,
            "LDP loads a pair"
        );
        assert_eq!(
            writes_reg(&rec, 0) + writes_reg(&rec, 1),
            2,
            "LDP writes both registers"
        );
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 64)],
                pred: None,
            },
            "STP",
            &STP,
        );
        assert_eq!(
            count(&rec, |a| matches!(a, SemanticAction::Store { .. })),
            1,
            "STP stores a pair"
        );
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Transaction {
                model: TransactionModel::PermittedMemorySubset
            }
        )));
        for (mnemonic, program, expected_loads, expected_stores) in
            [("LDNP", &LDNP, 1, 0), ("STNP", &STP, 0, 1)]
        {
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
            let rec = record_prog(
                &MockInsn {
                    ops: vec![xreg(0), xreg(1), mem(5, 64)],
                    pred: None,
                },
                mnemonic,
                program,
            );
            assert_eq!(
                count(&rec, |a| matches!(a, SemanticAction::Load { .. })),
                expected_loads,
                "{mnemonic} load count"
            );
            assert_eq!(
                count(&rec, |a| matches!(a, SemanticAction::Store { .. })),
                expected_stores,
                "{mnemonic} store count"
            );
            if expected_stores != 0 {
                assert!(rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Transaction {
                        model: TransactionModel::PermittedMemorySubset
                    }
                )));
            }
        }

        // LDPSW sign-extends each 32-bit word to 64.
        let rec = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 64)],
                pred: None,
            },
            "LDPSW",
            &LDPSW,
        );
        assert_eq!(
            count(
                &rec,
                |a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == 64)
            ),
            1
        );
        assert_eq!(
            count(&rec, |a| matches!(
                a,
                SemanticAction::Convert {
                    kind: ConvertKind::Sext,
                    ..
                }
            )),
            2,
            "LDPSW sign-extends both words"
        );
    }

    /// Adversarially pin the fault boundary of the multi-access forms. Loads and
    /// exclusive events must occur before the register state they produce, and
    /// pair-store writeback must not become visible before both stores complete.
    /// On normal completion, structured loads stage all elements before the explicit
    /// register writes. The guest supplies the register state of a faulting load.
    #[test]
    fn multi_access_and_exclusive_fault_order_is_structural() {
        let positions =
            |rec: &ActionRecorder, predicate: &dyn Fn(&SemanticAction) -> bool| -> Vec<usize> {
                rec.actions
                    .iter()
                    .enumerate()
                    .filter_map(|(position, action)| predicate(action).then_some(position))
                    .collect()
            };

        let ldp = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 64)],
                pred: None,
            },
            "LDP",
            &LDP,
        );
        let loads = positions(&ldp, &|action| {
            matches!(action, SemanticAction::Load { .. })
        });
        let destination_writes = positions(
            &ldp,
            &|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0 || reg.id.cid == 1),
        );
        assert_eq!(loads.len(), 1);
        assert_eq!(destination_writes.len(), 2);
        assert!(
            destination_writes
                .iter()
                .all(|position| *position > loads[0]),
            "a fault in either LDP access precedes both destination writes"
        );

        let post_index = OperandView::Memory(architectura_core::MemoryView {
            base: Some(RegisterDesc::physical(5, regmap::ARCH, 64)),
            index: None,
            index_signed: false,
            displacement: 16,
            size_bits: 64,
            segment: None,
            writeback: architectura_core::Writeback::Post,
            space: architectura_core::AddrSpace::Data,
        });
        let stp = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), post_index],
                pred: None,
            },
            "STP",
            &STP,
        );
        let stores = positions(&stp, &|action| {
            matches!(action, SemanticAction::Store { .. })
        });
        let base_writes = positions(
            &stp,
            &|action| matches!(action, SemanticAction::WriteRegCond { reg, cond: ValueRef::Imm { value: 1, bits: 1 }, .. } if reg.id.cid == 5),
        );
        assert_eq!(stores.len(), 1);
        assert_eq!(base_writes.len(), 1);
        assert!(
            base_writes[0] > stores[0],
            "STP writeback occurs only after the faulting compound store"
        );

        let ldxp = record_prog(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), mem(5, 128)],
                pred: None,
            },
            "LDXP",
            &LDXP,
        );
        let load_exclusive = positions(&ldxp, &|action| {
            matches!(action, SemanticAction::LoadExcl { .. })
        });
        let pair_writes = positions(
            &ldxp,
            &|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0 || reg.id.cid == 1),
        );
        assert_eq!(load_exclusive.len(), 1);
        assert_eq!(pair_writes.len(), 2);
        assert!(pair_writes
            .iter()
            .all(|position| *position > load_exclusive[0]));

        let stxp = record_prog(
            &MockInsn {
                ops: vec![
                    OperandView::Register(RegisterDesc::physical(0, regmap::ARCH, 32)),
                    xreg(1),
                    xreg(2),
                    mem(5, 128),
                ],
                pred: None,
            },
            "STXP",
            &STXP,
        );
        let store_exclusive = positions(&stxp, &|action| {
            matches!(action, SemanticAction::StoreExcl { .. })
        });
        let status_write = positions(
            &stxp,
            &|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0),
        );
        assert_eq!(store_exclusive.len(), 1);
        assert_eq!(status_write.len(), 1);
        assert!(
            status_write[0] > store_exclusive[0],
            "a faulting STXP event cannot publish a success/failure status"
        );

        let structured = record_vec(
            &VecMock {
                ops: vec![multireg(&[0, 1], 128), mem(5, 128)],
                shape: (32, 4),
            },
            "LD2",
            &LD2,
        );
        let element_loads = positions(&structured, &|action| {
            matches!(action, SemanticAction::Load { .. })
        });
        let vector_writes = positions(
            &structured,
            &|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0 || reg.id.cid == 1),
        );
        assert_eq!(element_loads.len(), 8);
        assert_eq!(vector_writes.len(), 2);
        assert!(
            vector_writes
                .iter()
                .all(|position| *position > element_loads[7]),
            "both normal-path register writes follow the last LD1 element load"
        );
        assert!(structured.actions.iter().all(|action| !matches!(
            action,
            SemanticAction::Transaction { .. }
                | SemanticAction::Progress { .. }
                | SemanticAction::Commit
        )));
    }

    #[test]
    fn prefetch_is_an_explicit_cache_visible_event() {
        let prefetch_op = imm(0, 5);
        for (mnemonic, program, address) in [
            ("PRFM", &PRFM, mem(5, 64)),
            ("PRFUM", &PRFUM, imm(0x1234_5000, 64)),
        ] {
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
            let rec = record_prog(
                &MockInsn {
                    ops: vec![prefetch_op.clone(), address],
                    pred: None,
                },
                mnemonic,
                program,
            );
            let descriptor = rec
                .actions
                .iter()
                .filter_map(SemanticAction::intrinsic_descriptor)
                .find(|descriptor| descriptor.identity.name == "arm.prefetch")
                .expect("prefetch emits one structured descriptor");
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Intrinsic { args, .. } if args.len() == 2
                )),
                "prefetch intrinsic must retain both prfop and address arguments"
            );
            assert_eq!(descriptor.identity.name, "arm.prefetch");
            assert!(descriptor.outputs.is_empty());
            let architectura_core::OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
                panic!("prefetch must declare its cache-visible memory event")
            };
            assert_eq!(events.len(), 1);
            let event = &events[0];
            assert_eq!(event.kind, MemoryEventKind::CacheOrPrefetchVisible);
            assert_eq!(event.class, MemoryAccessClass::Prefetch);
            assert_eq!(descriptor.inputs.len(), 2);
            assert_eq!(descriptor.inputs[0].role, OpaqueInputRole::Value);
            assert_eq!(descriptor.inputs[0].width, OpaqueBitWidth::Exact(5));
            assert_eq!(descriptor.inputs[1].role, OpaqueInputRole::Address);
            assert_eq!(event.address, Some(OpaqueValueRef::Input(1)));
            assert_eq!(event.may_fault, MayFaultPolicy::Never);
            assert!(
                descriptor.volatile,
                "prefetch must survive effect-aware DCE"
            );
            assert_eq!(
                count(&rec, |action| matches!(
                    action,
                    SemanticAction::Load { .. } | SemanticAction::Store { .. }
                )),
                0,
                "a prefetch is not a data transfer"
            );
        }
    }

    /// A vector instruction mock carrying a SIMD arrangement, so `ElemBits`/
    /// `LaneCount`/`IsVector` resolve as they would from a real `.<T>` operand.
    struct VecMock {
        ops: Vec<OperandView>,
        shape: (u16, u16),
    }
    impl InsnView for VecMock {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.ops[i].clone()
        }
        fn operand_width(&self) -> u16 {
            self.shape.0 * self.shape.1
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            4
        }
        fn vector_shape(&self) -> Option<(u16, u16)> {
            Some(self.shape)
        }
    }
    fn record_vec(
        insn: &VecMock,
        mnemonic: &'static str,
        prog: &'static SemProgram,
    ) -> ActionRecorder {
        let entry =
            SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default()).program(prog);
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, insn, &entry).expect("valid test semantics");
        }
        rec
    }

    /// The per-lane NEON programs fold over exactly `lanes` elements at the
    /// arrangement's element width — the shape flows from `vector_shape` through
    /// `ElemBits`/`LaneCount` with no per-instruction constants.
    #[test]
    fn neon_programs_fold_over_every_lane() {
        use architectura_core::BinOp;
        let count_binop = |rec: &ActionRecorder, want: BinOp| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op, .. } if *op == want))
                .count()
        };
        // `.4S` → 4 lanes of 32 bits.
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];

        // MLA: 4 lane multiplies + 4 lane adds.
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "MLA",
            &MLA,
        );
        assert_eq!(
            count_binop(&rec, BinOp::Mul),
            4,
            "MLA multiplies every lane"
        );
        assert_eq!(
            count_binop(&rec, BinOp::Add),
            4,
            "MLA accumulates every lane"
        );
        assert_eq!(writes_reg(&rec, 0), 1, "MLA writes its destination");

        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "MLS",
            &MLS,
        );
        assert_eq!(count_binop(&rec, BinOp::Mul), 4);
        assert_eq!(count_binop(&rec, BinOp::Sub), 4, "MLS subtracts every lane");

        for (mnemonic, program) in [("MLA", &MLA), ("MLS", &MLS)] {
            let q0 = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 2),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                q0.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits: 64,
                            ..
                        }
                    ))
                    .count(),
                3,
                "{mnemonic} Q=0 reads active Vd/Vn/Vm extents"
            );
            assert!(q0.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    to_bits: 128,
                    ..
                }
            )));
        }

        let indexed = LaneMock {
            ops: vvv(),
            lanes: vec![None, None, Some((32, 1))],
            shape: Some((32, 2)),
            width: 128,
        };
        let rec = record_lane(&indexed, "MLA", &MLA);
        assert_eq!(count_binop(&rec, BinOp::Mul), 2);
        assert_eq!(count_binop(&rec, BinOp::Add), 2);
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2,
            "indexed Vm remains physical-width while Vn/Vd use Q=0 active extents"
        );

        // Immediate shifts: `.8H` → 8 lanes of 16 bits, count = 3.
        let shifted = || vec![vreg(0, 128), vreg(1, 128), imm(3, 8)];
        for (mn, prog, op) in [
            ("SHL", &SHL, BinOp::Shl),
            ("SSHR", &SSHR, BinOp::AShr),
            ("USHR", &USHR, BinOp::LShr),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: shifted(),
                    shape: (16, 8),
                },
                mn,
                prog,
            );
            let expected = if mn == "SSHR" { 16 } else { 8 };
            assert_eq!(
                count_binop(&rec, op),
                expected,
                "{mn} emits its lane shifts and any sign-fill fallback with {op:?}"
            );
        }

        // The same MLA template, a different arrangement (`.16B` → 16 lanes of 8):
        // the lane count follows `vector_shape` with no change to the program.
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (8, 16),
            },
            "MLA",
            &MLA,
        );
        assert_eq!(
            count_binop(&rec, BinOp::Mul),
            16,
            "MLA .16B folds all 16 lanes"
        );
    }

    #[test]
    fn common_neon_integer_programs_are_compositional_and_qc_aware() {
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];

        let abs = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (8, 16),
            },
            "ABS",
            &ABS,
        );
        assert_eq!(
            abs.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::UnOp {
                        op: Un::Neg,
                        bits: 8,
                        ..
                    }
                ))
                .count(),
            16
        );

        // The min/max family is ONE `VecBinOp`, not an emit-time per-lane
        // compare/select `Unroll`. The recorder is a *scalarizing* reference
        // emitter (it takes `archsem-core`'s per-lane `vec_binop` default), so the
        // collapsed micro-op still shows up as one `BinOp` per lane — which is
        // exactly the point: the lane-wise value relation is unchanged, and a
        // backend with a packed min/max now sees one operation instead of a loop.
        for (mnemonic, program, operation) in [
            ("SMAX", &SMAX, Bin::SMax),
            ("UMAX", &UMAX, Bin::UMax),
            ("SMIN", &SMIN, Bin::SMin),
            ("UMIN", &UMIN, Bin::UMin),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp { op, bits: 16, .. } if *op == operation
                    ))
                    .count(),
                8,
                "{mnemonic} covers every lane"
            );
            assert!(
                !rec.actions
                    .iter()
                    .any(|action| matches!(action, SemanticAction::Select { .. })),
                "{mnemonic} must no longer spell a per-lane compare/select"
            );
        }

        let q0_minmax = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (16, 4),
            },
            "SMAX",
            &SMAX,
        );
        assert_eq!(
            q0_minmax
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2
        );

        for (mnemonic, program, saturated, raw) in [
            ("SQADD", &SQADD, Bin::AddSatS, Bin::Add),
            ("UQADD", &UQADD, Bin::AddSatU, Bin::Add),
            ("SQSUB", &SQSUB, Bin::SubSatS, Bin::Sub),
            ("UQSUB", &UQSUB, Bin::SubSatU, Bin::Sub),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            for operation in [saturated, raw] {
                assert_eq!(
                    rec.actions
                        .iter()
                        .filter(|action| matches!(
                            action,
                            SemanticAction::BinOp { op, bits: 16, .. } if *op == operation
                        ))
                        .count(),
                    8,
                    "{mnemonic} emits {operation:?} for every lane"
                );
            }
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::FPSR && reg.bits == 32
            )));
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: Bin::Shl,
                    b: ValueRef::Imm {
                        value: 27,
                        bits: 32
                    },
                    bits: 32,
                    ..
                }
            )));
        }

        for (mnemonic, program, extension, shift) in [
            ("SHADD", &SHADD, ConvertKind::Sext, Bin::AShr),
            ("UHADD", &UHADD, ConvertKind::Zext, Bin::LShr),
            ("SRHADD", &SRHADD, ConvertKind::Sext, Bin::AShr),
            ("URHADD", &URHADD, ConvertKind::Zext, Bin::LShr),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert { kind, to_bits: 17, .. } if *kind == extension
                    ))
                    .count(),
                16,
                "{mnemonic} widens both inputs"
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp { op, bits: 17, .. } if *op == shift
                    ))
                    .count(),
                8
            );
        }
    }

    #[test]
    fn neon_round_insert_and_long_shift_width_boundaries_are_total() {
        for (mnemonic, program, operation) in
            [("SRSHR", &SRSHR, Bin::AShr), ("URSHR", &URSHR, Bin::LShr)]
        {
            let rec = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), imm(16, 8)],
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp {
                            op,
                            b: ValueRef::Imm { value: 16, bits: 17 },
                            bits: 17,
                            ..
                        } if *op == operation
                    ))
                    .count(),
                8,
                "{mnemonic} shifts in widened 17-bit lanes"
            );
        }

        let sri = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), imm(16, 8)],
                shape: (16, 8),
            },
            "SRI",
            &SRI,
        );
        assert_eq!(
            sri.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: Bin::LShr,
                        b: ValueRef::Imm {
                            value: 16,
                            bits: 17
                        },
                        bits: 17,
                        ..
                    }
                ))
                .count(),
            8,
            "SRI #16 never authors a 16-bit shift-by-width"
        );

        let sli = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), imm(0, 8)],
                shape: (16, 4),
            },
            "SLI",
            &SLI,
        );
        assert!(sli.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Trunc,
                a: ValueRef::Reg(register),
                ..
            } if register.id.cid == 0
        )));

        for (mnemonic, program, extension) in [
            ("SSHLL", &SSHLL, ConvertKind::Sext),
            ("USHLL", &USHLL, ConvertKind::Zext),
            ("SSHLL2", &SSHLL2, ConvertKind::Sext),
            ("USHLL2", &USHLL2, ConvertKind::Zext),
        ] {
            let source_bits = if mnemonic.ends_with('2') { 128 } else { 64 };
            let rec = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, source_bits), imm(3, 8)],
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert { kind, to_bits: 16, .. } if *kind == extension
                    ))
                    .count(),
                8
            );
        }

        for (mnemonic, program) in [
            ("SRSHR", &SRSHR),
            ("URSHR", &URSHR),
            ("SLI", &SLI),
            ("SRI", &SRI),
            ("SSHLL", &SSHLL),
            ("USHLL", &USHLL),
            ("SSHLL2", &SSHLL2),
            ("USHLL2", &USHLL2),
        ] {
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }
    }

    #[test]
    fn neon_right_shift_width_boundary_is_total_and_selects_the_isa_fallback() {
        use architectura_core::BinOp;

        for (mnemonic, program, operation) in
            [("SSHR", &SSHR, BinOp::AShr), ("USHR", &USHR, BinOp::LShr)]
        {
            let rec = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), imm(16, 8)],
                    shape: (16, 8),
                },
                mnemonic,
                program,
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Compare {
                    op: CmpOp::ULt,
                    a: ValueRef::Imm {
                        value: 16,
                        bits: 16
                    },
                    b: ValueRef::Imm {
                        value: 16,
                        bits: 16
                    },
                    ..
                }
            )));
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op,
                        bits: 16,
                        ..
                    } if *op == operation
                )),
                "{mnemonic} still emits a backend-safe candidate"
            );
            assert!(
                rec.actions
                    .iter()
                    .filter_map(|action| match action {
                        SemanticAction::BinOp {
                            op, b, bits: 16, ..
                        } if *op == operation => Some(b),
                        _ => None,
                    })
                    .all(|count| !matches!(count, ValueRef::Imm { value, .. } if *value >= 16)),
                "{mnemonic} must never author the raw shift-by-width"
            );
            assert_eq!(writes_reg(&rec, 0), 1);
        }
    }

    #[test]
    fn neon_q0_immediate_shifts_read_active_extent_and_clear_upper_half() {
        let instruction = VecMock {
            // Real fixed-width SIMD operands name the physical 128-bit V
            // register even when the active arrangement is only `.2S`.
            ops: vec![vreg(0, 128), vreg(1, 128), imm(3, 8)],
            shape: (32, 2),
        };

        for (mnemonic, program, source_reads, uses_zext) in [
            ("SHL", &SHL, 1, true),
            ("SSHR", &SSHR, 1, true),
            ("USHR", &USHR, 1, true),
            ("SRSHR", &SRSHR, 1, false),
            ("URSHR", &URSHR, 1, false),
            ("SLI", &SLI, 2, true),
            ("SRI", &SRI, 2, false),
        ] {
            let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program);
            let verification = program
                .verify_for_insn(&instruction, &entry)
                .unwrap_or_else(|error| panic!("{mnemonic} Q=0 verification failed: {error}"));
            assert!(verification.obligations.is_empty(), "{mnemonic}");

            let recording = record_vec(&instruction, mnemonic, program);
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits: 64,
                            ..
                        }
                    ))
                    .count(),
                source_reads,
                "{mnemonic} reads only its active `.2S` source extent"
            );
            assert_eq!(
                recording.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Zext,
                        to_bits: 128,
                        ..
                    }
                )),
                uses_zext,
                "{mnemonic} rebuilds the physical destination as expected"
            );
            assert_eq!(writes_reg(&recording, 0), 1, "{mnemonic}");
        }
    }

    /// The NEON compare family lowers to a per-lane compare with the right
    /// signed/unsigned predicate, one comparison per lane.
    #[test]
    fn neon_compare_masks_per_lane() {
        use architectura_core::CmpOp;
        let count_cmp = |rec: &ActionRecorder, want: CmpOp| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Compare { op, .. } if *op == want))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        // `.4S` → 4 lanes.
        for (mn, prog, pred) in [
            ("CMEQ", &CMEQ, CmpOp::Eq),
            ("CMGT", &CMGT, CmpOp::SGt),
            ("CMGE", &CMGE, CmpOp::SGe),
            ("CMHI", &CMHI, CmpOp::UGt),
            ("CMHS", &CMHS, CmpOp::UGe),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(
                count_cmp(&rec, pred),
                4,
                "{mn} compares all 4 lanes with {pred:?}"
            );
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the mask once");
        }

        let q0 = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 2),
            },
            "CMEQ",
            &CMEQ,
        );
        assert_eq!(
            q0.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2,
            "Q=0 CMEQ reads only the active half of both physical sources"
        );
        assert!(q0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 128,
                ..
            }
        )));
    }

    /// CMTST is not an equality compare: it first intersects each source pair
    /// and tests that intersection for nonzero. Both the packed and scalar
    /// encodings must expand the one-bit predicate to an all-ones mask.
    #[test]
    fn neon_cmtst_tests_intersection_per_lane_and_scalar() {
        let vector = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 4),
            },
            "CMTST",
            &CMTST,
        );
        assert_eq!(
            vector
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: Bin::And,
                        bits: 32,
                        ..
                    }
                ))
                .count(),
            4,
            "CMTST .4S intersects every lane"
        );
        assert_eq!(
            vector
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Compare { op: CmpOp::Ne, .. }))
                .count(),
            4,
            "CMTST .4S tests every intersection for nonzero"
        );
        assert_eq!(writes_reg(&vector, 0), 1);

        let q0 = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 2),
            },
            "CMTST",
            &CMTST,
        );
        assert_eq!(
            q0.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2
        );
        assert!(q0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 128,
                ..
            }
        )));

        let scalar = record_prog(
            &MockInsn {
                ops: vec![vreg(0, 64), vreg(1, 64), vreg(2, 64)],
                pred: None,
            },
            "CMTST",
            &CMTST,
        );
        assert_eq!(
            scalar
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: Bin::And,
                        bits: 64,
                        ..
                    }
                ))
                .count(),
            1
        );
        assert_eq!(
            scalar
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Compare { op: CmpOp::Ne, .. }))
                .count(),
            1
        );
        assert!(scalar.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Sext,
                to_bits: 64,
                ..
            }
        )));
        assert_eq!(writes_reg(&scalar, 0), 1);
    }

    /// FACGE/FACGT apply absolute value to both operands before the ordered FP
    /// comparison. The mask is compositional; FPCR/FPSR/trap behavior remains a
    /// single structured boundary rather than disappearing from the contract.
    #[test]
    fn neon_absolute_fp_compares_have_exact_mask_and_fp_state_boundary() {
        for (mnemonic, program, predicate, marker) in [
            ("FACGE", &FACGE, "fp.cmp.oge", "aarch64.facge.effects"),
            ("FACGT", &FACGT, "fp.cmp.ogt", "aarch64.facgt.effects"),
        ] {
            let vector = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                    shape: (32, 4),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                vector
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, "fp.abs"))
                    .count(),
                0,
                "{mnemonic} computes absolute ordering with integer magnitudes"
            );
            assert_eq!(
                vector
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, predicate))
                    .count(),
                0,
                "{mnemonic} uses no backend FP predicate"
            );
            assert_eq!(
                vector
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, marker))
                    .count(),
                1,
                "{mnemonic} retains one instruction-level FP-state boundary"
            );
            assert_eq!(writes_reg(&vector, 0), 1);

            let q0 = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                    shape: (32, 2),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                q0.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits: 64,
                            ..
                        }
                    ))
                    .count(),
                2,
                "{mnemonic} Q=0 ignores both sources' upper halves"
            );

            let scalar = record_prog(
                &MockInsn {
                    ops: vec![vreg(0, 64), vreg(1, 64), vreg(2, 64)],
                    pred: None,
                },
                mnemonic,
                program,
            );
            assert_eq!(
                scalar
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, "fp.abs"))
                    .count(),
                0
            );
            assert_eq!(
                scalar
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, predicate))
                    .count(),
                0
            );
            assert_eq!(
                scalar
                    .actions
                    .iter()
                    .filter(|action| intrinsic_named(action, marker))
                    .count(),
                1
            );
            assert_eq!(writes_reg(&scalar, 0), 1);
        }
    }

    /// Horizontal reductions fold all `lanes` of `Vn` to one scalar: ADDV uses
    /// `lanes-1` adds; the min/max reductions use `lanes-1` compare+selects.
    #[test]
    fn neon_reductions_fold_all_lanes() {
        use architectura_core::{BinOp, CmpOp};
        let vv = || vec![vreg(0, 32), vreg(1, 128)]; // Vd (scalar), Vn.4S
        let rec = record_vec(
            &VecMock {
                ops: vv(),
                shape: (32, 4),
            },
            "ADDV",
            &ADDV,
        );
        let adds = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. }))
            .count();
        assert_eq!(adds, 3, "ADDV folds 4 lanes with 3 adds");
        assert_eq!(writes_reg(&rec, 0), 1, "ADDV writes the scalar result");

        let q0 = record_vec(
            &VecMock {
                // Real farm64 Q=0 operands still name the physical 128-bit Vn;
                // only the active eight byte lanes participate.
                ops: vec![vreg(0, 8), vreg(1, 128)],
                shape: (8, 8),
            },
            "ADDV",
            &ADDV,
        );
        assert!(q0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Trunc,
                to_bits: 64,
                ..
            }
        )));
        for (mn, prog, pred) in [
            ("SMAXV", &SMAXV, CmpOp::SGt),
            ("UMAXV", &UMAXV, CmpOp::UGt),
            ("SMINV", &SMINV, CmpOp::SLt),
            ("UMINV", &UMINV, CmpOp::ULt),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            let cmps = rec
                .actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Compare { op, .. } if *op == pred))
                .count();
            assert_eq!(cmps, 3, "{mn} folds with 3 {pred:?} compares");
        }
    }

    /// The long-form widening ops walk every lane, extend narrow→wide (or truncate
    /// wide→narrow), and combine at the wide width. `.8H`←`.8B` → 8 lanes.
    #[test]
    fn neon_widening_walks_every_lane() {
        use architectura_core::BinOp;
        let sexts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        SemanticAction::Convert {
                            kind: ConvertKind::Sext,
                            ..
                        }
                    )
                })
                .count()
        };
        let muls = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Mul, .. }))
                .count()
        };
        // SXTL Vd.8H, Vn.8B: 8 sign-extends.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 64)],
                shape: (16, 8),
            },
            "SXTL",
            &SXTL,
        );
        assert_eq!(sexts(&rec), 8, "SXTL sign-extends all 8 lanes");
        assert_eq!(writes_reg(&rec, 0), 1);
        // XTN Vd.8B, Vn.8H: 8 truncations.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 64), vreg(1, 128)],
                shape: (8, 8),
            },
            "XTN",
            &XTN,
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        ..
                    }
                ))
                .count(),
            8,
            "XTN truncates all 8 lanes"
        );
        // SMLAL Vd.8H, Vn.8B, Vm.8B: 8 wide multiplies + 16 sign-extends (2 srcs/lane).
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 64), vreg(2, 64)],
                shape: (16, 8),
            },
            "SMLAL",
            &SMLAL,
        );
        assert_eq!(muls(&rec), 8, "SMLAL multiplies all 8 lanes");
        assert_eq!(
            sexts(&rec),
            16,
            "SMLAL sign-extends both narrow sources per lane"
        );
        // The high-half `…2` forms share the shape (8 lanes), reading the top half.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (16, 8),
            },
            "SXTL2",
            &SXTL2,
        );
        assert_eq!(sexts(&rec), 8, "SXTL2 sign-extends all 8 high-half lanes");
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (16, 8),
            },
            "SMLAL2",
            &SMLAL2,
        );
        assert_eq!(muls(&rec), 8, "SMLAL2 multiplies all 8 high-half lanes");
        // XTN2 Vd.16B, Vn.8H: narrow 8 wide lanes into the high half (8 truncations).
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (8, 16),
            },
            "XTN2",
            &XTN2,
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        ..
                    }
                ))
                .count(),
            8,
            "XTN2 truncates 8 wide lanes"
        );
        // UADDLV Hd, Vn.8B: widen each byte then fold-add (8 zexts + 8 adds).
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 16), vreg(1, 64)],
                shape: (8, 8),
            },
            "UADDLV",
            &UADDLV,
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Zext,
                        ..
                    }
                ))
                .count(),
            8,
            "UADDLV zero-extends each lane"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Add,
                        ..
                    }
                ))
                .count(),
            8,
            "UADDLV folds with 8 adds"
        );
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 16), vreg(1, 64)],
                shape: (8, 8),
            },
            "SADDLV",
            &SADDLV,
        );
        assert_eq!(sexts(&rec), 8, "SADDLV sign-extends each lane");
    }

    /// The permutes build one destination lane per iteration (one `vec.insert`
    /// each); `ADDP` additionally emits one add per output pair.
    #[test]
    fn neon_permutes_build_every_lane() {
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        for (mn, prog) in [
            ("REV64", &REV64),
            ("ZIP1", &ZIP1),
            ("TRN1", &TRN1),
            ("UZP1", &UZP1),
            ("ZIP2", &ZIP2),
            ("TRN2", &TRN2),
            ("UZP2", &UZP2),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(inserts(&rec), 4, "{mn} builds all 4 lanes");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes its destination once");
        }
        // EXT .16B needs the byte-index immediate; 16 byte lanes.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128), imm(4, 8)],
                shape: (8, 16),
            },
            "EXT",
            &EXT,
        );
        assert_eq!(inserts(&rec), 16, "EXT .16B builds 16 byte lanes");
        // ADDP: 4 output lanes → 4 pairwise sums.
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "ADDP",
            &ADDP,
        );
        let adds = rec
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Add,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(adds, 4, "ADDP produces 4 pairwise sums");

        let scalar = record_vec(
            &VecMock {
                // ADDP D0, V1.2D: source arrangement is still vector-shaped,
                // but two operands select the scalar pairwise form.
                ops: vec![vreg(0, 64), vreg(1, 128)],
                shape: (64, 2),
            },
            "ADDP",
            &ADDP,
        );
        assert_eq!(
            scalar
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::Add,
                        bits: 64,
                        ..
                    }
                ))
                .count(),
            1
        );
        assert_eq!(inserts(&scalar), 0, "scalar ADDP writes one scalar result");
        assert_eq!(writes_reg(&scalar, 0), 1);
    }

    /// A mock exposing per-operand lane specs (`Vn.S[i]`), so `OperandLane`/
    /// `OperandLaneBits`/`OperandHasLane` resolve for the lane-indexed moves.
    struct LaneMock {
        ops: Vec<OperandView>,
        lanes: Vec<Option<(u16, u32)>>,
        shape: Option<(u16, u16)>,
        width: u16,
    }
    impl InsnView for LaneMock {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.ops[i].clone()
        }
        fn operand_width(&self) -> u16 {
            self.width
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            4
        }
        fn vector_shape(&self) -> Option<(u16, u16)> {
            self.shape
        }
        fn operand_lane(&self, i: usize) -> Option<(u16, u32)> {
            self.lanes.get(i).copied().flatten()
        }
    }
    fn record_lane(
        insn: &LaneMock,
        mnemonic: &'static str,
        prog: &'static SemProgram,
    ) -> ActionRecorder {
        let entry =
            SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default()).program(prog);
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, insn, &entry).expect("valid test semantics");
        }
        rec
    }

    /// The lane-indexed moves recover the dropped lane index: `UMOV`/`SMOV`
    /// extract+extend a lane to a GP register; `DUP` element/general and the
    /// farm64 `MOV` alias of `INS` branch on `OperandHasLane`.
    #[test]
    fn neon_lane_indexed_moves() {
        let has =
            |rec: &ActionRecorder, name: &str| rec.actions.iter().any(|a| intrinsic_named(a, name));
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };

        // UMOV Wd, Vn.S[2] → extract lane + zero-extend.
        let umov = LaneMock {
            ops: vec![vreg(0, 32), vreg(1, 128)],
            lanes: vec![None, Some((32, 2))],
            shape: None,
            width: 32,
        };
        let rec = record_lane(&umov, "UMOV", &UMOV);
        assert!(has(&rec, "vec.extract"), "UMOV extracts the lane");
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Zext,
                        ..
                    }
                ))
                .count(),
            2,
            "UMOV zero-extends the lane, then the W write zero-extends into X"
        );
        let rec = record_lane(&umov, "SMOV", &SMOV);
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Sext,
                        ..
                    }
                ))
                .count(),
            1,
            "SMOV sign-extends"
        );

        // DUP element (Vn.S[2]) vs DUP general (Wn): both broadcast to 4 lanes,
        // only the element form extracts a lane first.
        let dup_elem = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            lanes: vec![None, Some((32, 2))],
            shape: Some((32, 4)),
            width: 128,
        };
        let rec = record_lane(&dup_elem, "DUP", &DUP);
        assert!(
            has(&rec, "vec.extract"),
            "DUP element extracts the source lane"
        );
        assert_eq!(inserts(&rec), 4, "DUP broadcasts to 4 lanes");
        let dup_gen = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 32)],
            lanes: vec![None, None],
            shape: Some((32, 4)),
            width: 128,
        };
        let rec = record_lane(&dup_gen, "DUP", &DUP);
        assert!(
            !has(&rec, "vec.extract"),
            "DUP general reads a GP register directly"
        );
        assert_eq!(inserts(&rec), 4, "DUP general broadcasts to 4 lanes");

        let dup_q0 = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 32)],
            lanes: vec![None, None],
            shape: Some((32, 2)),
            width: 128,
        };
        let rec = record_lane(&dup_q0, "DUP", &DUP);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 128,
                ..
            }
        )));

        // The decoder spells INS element as MOV: extract from Vn lane, insert
        // into one Vd lane while preserving every other destination lane.
        let ins = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            lanes: vec![Some((32, 1)), Some((32, 2))],
            shape: None,
            width: 128,
        };
        let rec = record_lane(&ins, "MOV", &MOV);
        assert!(
            has(&rec, "vec.extract"),
            "MOV/INS element extracts the source lane"
        );
        assert_eq!(inserts(&rec), 1, "MOV/INS writes exactly one lane");
        assert!(std::ptr::eq(program_for("MOV").unwrap(), &MOV));

        let plain_mov = LaneMock {
            ops: vec![xreg(0), xreg(1)],
            lanes: vec![None, None],
            shape: None,
            width: 64,
        };
        let rec = record_lane(&plain_mov, "MOV", &MOV);
        assert_eq!(inserts(&rec), 0, "ordinary MOV remains a direct copy");
        assert_eq!(writes_reg(&rec, 0), 1);

        let fmov_top = LaneMock {
            ops: vec![xreg(0), vreg(1, 128)],
            lanes: vec![None, Some((64, 1))],
            // farm64 normalizes this transfer to a scalar-shaped source even
            // though the selected lane is the physical register's high qword.
            shape: None,
            width: 64,
        };
        let rec = record_lane(&fmov_top, "FMOV", &FMOV);
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::BinOp {
                op: Bin::LShr,
                bits: 128,
                ..
            }
        )));
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Trunc,
                to_bits: 64,
                ..
            }
        )));
        assert!(
            !has(&rec, "vec.extract"),
            "top-lane FMOV uses physical bit extraction, independent of normalized lane count"
        );
    }

    fn multireg(nums: &[u32], bits: u16) -> OperandView {
        OperandView::MultiReg(
            nums.iter()
                .map(|&n| RegisterDesc::physical(n, regmap::ARCH, bits))
                .collect(),
        )
    }

    /// Structured loads/stores build/consume every register×lane: `LDn`/`STn` touch
    /// `n × lanes` elements; `LD1R` loads one element per register and broadcasts.
    #[test]
    fn structured_load_store_deinterleave() {
        let loads = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Load { .. }))
                .count()
        };
        let stores = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Store { .. }))
                .count()
        };
        let writes = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
                .count()
        };
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };

        // LD2 {V0.16B, V1.16B}, [X5]: 2 regs × 16 byte lanes = 32 loads, 2 writes.
        let rec = record_vec(
            &VecMock {
                ops: vec![multireg(&[0, 1], 128), mem(5, 128)],
                shape: (8, 16),
            },
            "LD2",
            &LD2,
        );
        assert_eq!(loads(&rec), 32, "LD2 loads n×lanes elements");
        assert_eq!(writes(&rec), 2, "LD2 writes both registers");

        // LD1 {V0.16B}, [X5]: one register, 16 lanes.
        let rec = record_vec(
            &VecMock {
                ops: vec![multireg(&[0], 128), mem(5, 128)],
                shape: (8, 16),
            },
            "LD1",
            &LD1,
        );
        assert_eq!(loads(&rec), 16, "LD1 loads one register's lanes");
        assert_eq!(writes(&rec), 1);

        // ST3 {V0.4S, V1.4S, V2.4S}, [X5]: 3 regs × 4 lanes = 12 stores.
        let rec = record_vec(
            &VecMock {
                ops: vec![multireg(&[0, 1, 2], 128), mem(5, 128)],
                shape: (32, 4),
            },
            "ST3",
            &ST3,
        );
        assert_eq!(stores(&rec), 12, "ST3 stores n×lanes elements");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Transaction {
                model: TransactionModel::Aarch64StructuredStore
            }
        )));

        // LD1R {V0.4S}, [X5]: one element loaded, broadcast to 4 lanes.
        let rec = record_vec(
            &VecMock {
                ops: vec![multireg(&[0], 128), mem(5, 128)],
                shape: (32, 4),
            },
            "LD1R",
            &LD1R,
        );
        assert_eq!(loads(&rec), 1, "LD1R loads a single element");
        assert_eq!(inserts(&rec), 4, "LD1R broadcasts across all lanes");
    }

    #[test]
    fn structured_memory_expansion_retains_lane_and_operand_role_per_raw_event() {
        let load = record_vec(
            &VecMock {
                ops: vec![multireg(&[0, 1], 128), mem(5, 128)],
                shape: (32, 2),
            },
            "LD2",
            &LD2,
        )
        .finish(ControlEffect::FallThrough)
        .unwrap();

        let mut load_lanes = Vec::new();
        let mut address_lanes = Vec::new();
        let mut insert_lanes = Vec::new();
        for event in load.events() {
            let RecordedEventKind::Action(action) = &event.kind else {
                continue;
            };
            let Some(site) = event
                .semantic_site
                .and_then(|site| load.semantic_site(site))
            else {
                continue;
            };
            if matches!(action.as_ref(), SemanticAction::Load { .. }) {
                assert_eq!(
                    site.operand(),
                    Some(SemanticOperandSite::new(1, SemanticOperandRole::MemoryData))
                );
                load_lanes.push(site.lane());
            }
            if site.operand() == Some(SemanticOperandSite::new(1, SemanticOperandRole::Address)) {
                address_lanes.push(site.lane());
            }
            if intrinsic_named(action, "vec.insert") {
                assert_eq!(
                    site.operand(),
                    Some(SemanticOperandSite::new(0, SemanticOperandRole::Write))
                );
                insert_lanes.push(site.lane());
            }
        }
        assert_eq!(load_lanes.len(), 4);
        assert_eq!(
            load_lanes.iter().filter(|lane| **lane == Some(0)).count(),
            2
        );
        assert_eq!(
            load_lanes.iter().filter(|lane| **lane == Some(1)).count(),
            2
        );
        assert!(address_lanes.contains(&Some(0)));
        assert!(address_lanes.contains(&Some(1)));
        assert_eq!(insert_lanes.len(), 4);
        assert!(insert_lanes.iter().all(Option::is_some));

        let store = record_vec(
            &VecMock {
                ops: vec![multireg(&[0, 1], 128), mem(5, 128)],
                shape: (32, 2),
            },
            "ST2",
            &ST2,
        )
        .finish(ControlEffect::FallThrough)
        .unwrap();
        let mut store_lanes = Vec::new();
        let mut extract_lanes = Vec::new();
        for event in store.events() {
            let RecordedEventKind::Action(action) = &event.kind else {
                continue;
            };
            let Some(site) = event
                .semantic_site
                .and_then(|site| store.semantic_site(site))
            else {
                continue;
            };
            if matches!(action.as_ref(), SemanticAction::Store { .. }) {
                assert_eq!(
                    site.operand(),
                    Some(SemanticOperandSite::new(1, SemanticOperandRole::MemoryData))
                );
                store_lanes.push(site.lane());
            }
            if intrinsic_named(action, "vec.extract") {
                assert_eq!(
                    site.operand(),
                    Some(SemanticOperandSite::new(0, SemanticOperandRole::Read))
                );
                extract_lanes.push(site.lane());
            }
        }
        assert_eq!(store_lanes.len(), 4);
        assert_eq!(extract_lanes.len(), 4);
        assert!(store_lanes.iter().all(Option::is_some));
        assert!(extract_lanes.iter().all(Option::is_some));
    }

    /// The single-structure form `LD1 {V0.S, V1.S}[2], [X5]` shares the `LD1`
    /// mnemonic but carries a lane on the register list: it loads one element per
    /// register into lane 2, preserving the other lanes (read-modify-insert).
    #[test]
    fn structured_single_lane_form() {
        let loads = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Load { .. }))
                .count()
        };
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        let writes = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
                .count()
        };

        let insn = LaneMock {
            ops: vec![multireg(&[0, 1], 128), mem(5, 128)],
            lanes: vec![Some((32, 2)), None], // list operand carries lane 2
            shape: None,                      // not a whole-register access
            width: 128,
        };
        let rec = record_lane(&insn, "LD1", &LD1);
        assert_eq!(loads(&rec), 2, "one element per register");
        assert_eq!(inserts(&rec), 2, "each element inserted into its lane");
        assert_eq!(
            writes(&rec),
            2,
            "both registers written, other lanes preserved"
        );

        // ST1 {V0.S, V1.S}[2], [X5]: store lane 2 of each register.
        let stores = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Store { .. }))
                .count()
        };
        let rec = record_lane(&insn, "ST1", &ST1);
        assert_eq!(stores(&rec), 2, "one store per register");
        assert!(rec.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Transaction {
                model: TransactionModel::Aarch64StructuredStore
            }
        )));
    }

    /// The last scalar/vector holdouts: `SSHL`/`USHL` select left-vs-right per lane
    /// on the sign of the count; `SMULH`/`UMULH` take the widening product's high
    /// half; long multiply-add/subtract/negate extend their 32-bit sources before
    /// the 64-bit arithmetic.
    #[test]
    fn variable_shift_and_long_multiply() {
        use architectura_core::BinOp;
        // SSHL .4S: six selects per lane totalize magnitude, direction, and
        // both positive/negative out-of-range behavior.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 4),
            },
            "SSHL",
            &SSHL,
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count(),
            24,
            "SSHL totalizes every signed-count path for all 4 lanes"
        );
        // The shift count is the sign-extended low byte: each of the 4 lanes
        // truncates the count to 8 bits and sign-extends it (ARM `SInt(Elem<7:0>)`).
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 8,
                        ..
                    }
                ))
                .count(),
            4,
            "SSHL takes only the low byte of each count"
        );
        for (mnemonic, program) in [("SSHL", &SSHL), ("USHL", &USHL)] {
            let q0 = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                    shape: (32, 2),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                q0.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits: 64,
                            ..
                        }
                    ))
                    .count(),
                2,
                "{mnemonic} Q=0 reads active value and count vectors"
            );
            assert!(q0.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    to_bits: 128,
                    ..
                }
            )));
        }
        // SMULH: widening multiply then take the high half (truncate after shift).
        let rec = record_dyn(
            &MockInsn {
                ops: vec![xreg(0), xreg(1), xreg(2)],
                pred: None,
            },
            &SemEntry::sem("SMULH", Pattern::Nop, OpKind::None, Default::default()).program(&SMULH),
        );
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideS,
                    ..
                }
            )),
            "SMULH uses a widening multiply"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::Convert {
                    kind: ConvertKind::Trunc,
                    ..
                }
            )),
            "SMULH truncates the shifted product to the high half"
        );
        // SMADDL Xd, Wn, Wm, Xa: sign-extend both sources, multiply, accumulate.
        let wreg = |num| OperandView::Register(RegisterDesc::physical(num, regmap::ARCH, 32));
        let rec = record_dyn(
            &MockInsn {
                ops: vec![xreg(0), wreg(1), wreg(2), xreg(3)],
                pred: None,
            },
            &SemEntry::sem("SMADDL", Pattern::Nop, OpKind::None, Default::default())
                .program(&SMADDL),
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::Convert {
                        kind: ConvertKind::Sext,
                        ..
                    }
                ))
                .count(),
            2,
            "SMADDL sign-extends both 32-bit sources"
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. })),
            "SMADDL accumulates"
        );

        for (mnemonic, program, extension) in [
            ("SMSUBL", &SMSUBL, ConvertKind::Sext),
            ("UMSUBL", &UMSUBL, ConvertKind::Zext),
        ] {
            let rec = record_dyn(
                &MockInsn {
                    ops: vec![xreg(0), wreg(1), wreg(2), xreg(3)],
                    pred: None,
                },
                &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert { kind, to_bits: 64, .. } if *kind == extension
                    ))
                    .count(),
                2
            );
            assert!(rec
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::BinOp { op: BinOp::Sub, .. })));
        }

        for (mnemonic, program, extension) in [
            ("SMNEGL", &SMNEGL, ConvertKind::Sext),
            ("UMNEGL", &UMNEGL, ConvertKind::Zext),
        ] {
            let rec = record_dyn(
                &MockInsn {
                    ops: vec![xreg(0), wreg(1), wreg(2)],
                    pred: None,
                },
                &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert { kind, to_bits: 64, .. } if *kind == extension
                    ))
                    .count(),
                2
            );
            assert!(rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: BinOp::Sub,
                    a: ValueRef::Imm { value: 0, bits: 64 },
                    ..
                }
            )));
        }
    }

    /// `MOVI` broadcasts the per-element immediate to every lane; `MVNI` inverts
    /// it first.
    #[test]
    fn neon_movi_broadcasts_immediate() {
        use architectura_core::UnOp;
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), imm(0xAB, 32)],
                shape: (32, 4),
            },
            "MOVI",
            &MOVI,
        );
        assert_eq!(inserts(&rec), 4, "MOVI broadcasts to all 4 lanes");
        assert_eq!(writes_reg(&rec, 0), 1);
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), imm(0xAB, 32)],
                shape: (32, 4),
            },
            "MVNI",
            &MVNI,
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::UnOp { op: UnOp::Not, .. })),
            "MVNI inverts the immediate"
        );
        assert_eq!(inserts(&rec), 4, "MVNI broadcasts to all 4 lanes");
    }

    /// A mock exposing operand `1`'s left-shift, for `MOVK`'s field position.
    struct ShiftMock {
        ops: Vec<OperandView>,
        shift1: u32,
    }
    impl InsnView for ShiftMock {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.ops[i].clone()
        }
        fn operand_width(&self) -> u16 {
            64
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            4
        }
        fn operand_shift(&self, i: usize) -> Option<u32> {
            (i == 1).then_some(self.shift1)
        }
    }

    /// `MOVK` clears the shifted 16-bit field (`AndNot` with `0xFFFF << s`) and
    /// merges the pre-shifted immediate (`Or`), leaving the rest of `Rd` intact.
    #[test]
    fn movk_merges_shifted_field() {
        use architectura_core::BinOp;
        let insn = ShiftMock {
            ops: vec![xreg(0), imm(0xABu64 << 16, 64)],
            shift1: 16,
        };
        let entry =
            SemEntry::sem("MOVK", Pattern::Nop, OpKind::None, Default::default()).program(&MOVK);
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, &insn, &entry).expect("valid test semantics");
        }
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::AndNot,
                    ..
                }
            )),
            "MOVK clears the field with AndNot"
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Or, .. })),
            "MOVK merges the immediate with Or"
        );
        assert_eq!(writes_reg(&rec, 0), 1, "MOVK writes Rd once");
    }

    fn record_dyn(insn: &dyn InsnView, entry: &SemEntry) -> ActionRecorder {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(A64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile,
                insn_va: 0,
                next_va: 4,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, insn, &resolved(entry)).expect("valid test semantics");
        }
        rec
    }

    /// The `ADD` program folds per lane for a packed arrangement but stays a
    /// single scalar op otherwise — so `ADD Vd.4S,...` never lets carries cross
    /// lane boundaries, while scalar `ADD Xd,Xn,Xm` is one add.
    #[test]
    fn vector_arithmetic_folds_per_lane() {
        use architectura_core::BinOp;
        let add = &ARM64_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == "ADD")
            .expect("ADD entry")
            .program(program_for("ADD").expect("ADD program"));
        let adds = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. }))
                .count()
        };

        // Packed `.4S`: four independent lane adds.
        let vec_insn = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            shape: (32, 4),
        };
        assert_eq!(
            adds(&record_dyn(&vec_insn, add)),
            4,
            "ADD.4S adds each lane independently"
        );

        // Scalar: exactly one add (the `IsVector` branch is not taken).
        let scalar = MockInsn {
            ops: vec![xreg(0), xreg(1), xreg(2)],
            pred: None,
        };
        assert_eq!(
            adds(&record_dyn(&scalar, add)),
            1,
            "scalar ADD is a single add"
        );
    }

    /// Packed FP arithmetic (`FADD Vd.4S` …) folds one typed `FpBinOp` per lane
    /// instead of a single bogus full-width op. (The scalar test above proves the
    /// `vector_shape`-less form still emits exactly one.)
    #[test]
    fn neon_fp_arithmetic_folds_per_lane() {
        use architectura_core::FpOp;
        let count_fp = |rec: &ActionRecorder, want: FpOp| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::FpBinOp { op, .. } if *op == want))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        for (mn, prog, op) in [
            ("FADD", &FADD, FpOp::Add),
            ("FSUB", &FSUB, FpOp::Sub),
            ("FMUL", &FMUL, FpOp::Mul),
            ("FMULX", &FMULX, FpOp::MulX),
            ("FDIV", &FDIV, FpOp::Div),
        ] {
            // `.4S` → 4 lanes of f32.
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(count_fp(&rec, op), 4, "{mn} .4S folds all 4 f32 lanes");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the destination once");
            // `.2D` → 2 lanes of f64: same program, different arrangement.
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (64, 2),
                },
                mn,
                prog,
            );
            assert_eq!(count_fp(&rec, op), 2, "{mn} .2D folds all 2 f64 lanes");
        }
    }

    /// Packed FP unary (`FSQRT Vd.<T>`) folds one named FP
    /// op per lane (the recorder renders each as an `fp.*` intrinsic).
    #[test]
    fn neon_fp_unary_folds_per_lane() {
        let fp_ops = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_name_starts_with(a, "fp."))
                .count()
        };
        let vv = || vec![vreg(0, 128), vreg(1, 128)];
        {
            let (mn, prog) = ("FSQRT", &FSQRT);
            let rec = record_vec(
                &VecMock {
                    ops: vv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(fp_ops(&rec), 4, "{mn} .4S folds all 4 lanes");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the destination once");
        }
    }

    #[test]
    fn neon_q0_fp_vectors_use_active_extent_and_clear_upper_half() {
        let instruction = VecMock {
            // Real farm64 fixed-width vector operands name the 128-bit V
            // register even for a Q=0 `.2S` arrangement.
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (32, 2),
        };
        let entry =
            SemEntry::sem("FABS", Pattern::Nop, OpKind::None, Default::default()).program(&FABS);
        let verification = FABS
            .verify_for_insn(&instruction, &entry)
            .expect("Q=0 FABS program must verify against real-width operands");
        assert!(verification.obligations.is_empty());

        let recording = record_vec(&instruction, "FABS", &FABS);
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Trunc,
                to_bits: 64,
                ..
            }
        )));
        assert!(recording
            .actions
            .iter()
            .any(|action| intrinsic_name_starts_with(action, "aarch64.fp.sign.controls")));

        let binary = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            shape: (32, 2),
        };
        let entry =
            SemEntry::sem("FADD", Pattern::Nop, OpKind::None, Default::default()).program(&FADD);
        let verification = FADD
            .verify_for_insn(&binary, &entry)
            .expect("Q=0 FADD program must verify against real-width operands");
        assert!(verification.obligations.is_empty());
        let recording = record_vec(&binary, "FADD", &FADD);
        assert_eq!(
            recording
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2,
            "both physical source registers are truncated to the Q=0 extent"
        );
        assert!(recording.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 128,
                ..
            }
        )));
    }

    #[test]
    fn neon_pairwise_long_extends_pairs_and_accumulates_per_wide_lane() {
        let instruction = VecMock {
            // SADDLP V0.4H, V1.8B (Q=0, physical V registers stay 128-bit).
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (16, 4),
        };
        let conversions = |recording: &ActionRecorder, kind: ConvertKind| {
            recording
                .actions
                .iter()
                .filter(|action| {
                    matches!(action, SemanticAction::Convert { kind: got, to_bits: 16, .. } if *got == kind)
                })
                .count()
        };
        let adds = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::BinOp {
                            op: Bin::Add,
                            bits: 16,
                            ..
                        }
                    )
                })
                .count()
        };

        for (mnemonic, program, extension) in [
            ("SADDLP", &SADDLP, ConvertKind::Sext),
            ("UADDLP", &UADDLP, ConvertKind::Zext),
        ] {
            let recording = record_vec(&instruction, mnemonic, program);
            assert_eq!(conversions(&recording, extension), 8);
            assert_eq!(adds(&recording), 4);
            assert_eq!(writes_reg(&recording, 0), 1);
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }

        for (mnemonic, program, extension) in [
            ("SADALP", &SADALP, ConvertKind::Sext),
            ("UADALP", &UADALP, ConvertKind::Zext),
        ] {
            let recording = record_vec(&instruction, mnemonic, program);
            assert_eq!(conversions(&recording, extension), 8);
            assert_eq!(adds(&recording), 8, "pair add plus destination accumulate");
            assert_eq!(writes_reg(&recording, 0), 1);
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }
    }

    #[test]
    fn neon_fp_pairwise_and_across_reductions_keep_operation_families_distinct() {
        let fp_count = |recording: &ActionRecorder, wanted: FpOp| {
            recording
                .actions
                .iter()
                .filter(
                    |action| matches!(action, SemanticAction::FpBinOp { op, .. } if *op == wanted),
                )
                .count()
        };
        let marker_count = |recording: &ActionRecorder, wanted: &str| {
            recording
                .actions
                .iter()
                .filter_map(SemanticAction::intrinsic_descriptor)
                .filter(|descriptor| descriptor.identity.name == wanted)
                .count()
        };

        let vector_pair = VecMock {
            // FADDP V0.2S, V1.2S, V2.2S (Q=0).
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            shape: (32, 2),
        };
        let recording = record_vec(&vector_pair, "FADDP", &FADDP);
        assert_eq!(fp_count(&recording, FpOp::Add), 2);
        assert_eq!(marker_count(&recording, "aarch64.faddp.vector.effects"), 1);
        assert_eq!(writes_reg(&recording, 0), 1);

        let scalar_pair = VecMock {
            // FMAXNMP S0, V1.2S: the vector source supplies the arrangement,
            // while operand count selects the scalar-pairwise form.
            ops: vec![vreg(0, 32), vreg(1, 128)],
            shape: (32, 2),
        };
        let recording = record_vec(&scalar_pair, "FMAXNMP", &FMAXNMP);
        assert_eq!(fp_count(&recording, FpOp::MaxNm), 0);
        assert_eq!(fp_count(&recording, FpOp::Max), 0);
        assert_eq!(
            marker_count(&recording, crate::arm64::fp_minmax::UNDERFLOW_QUERY_ID),
            1
        );
        assert_eq!(
            marker_count(&recording, "aarch64.fmaxnmp.scalar.effects"),
            1
        );

        let across = VecMock {
            ops: vec![vreg(0, 32), vreg(1, 128)],
            shape: (32, 4),
        };
        for (mnemonic, program, operation, marker) in [
            ("FMAXV", &FMAXV, FpOp::Max, "aarch64.fmaxv.effects"),
            ("FMINV", &FMINV, FpOp::Min, "aarch64.fminv.effects"),
            ("FMAXNMV", &FMAXNMV, FpOp::MaxNm, "aarch64.fmaxnmv.effects"),
            ("FMINNMV", &FMINNMV, FpOp::MinNm, "aarch64.fminnmv.effects"),
        ] {
            let recording = record_vec(&across, mnemonic, program);
            assert_eq!(fp_count(&recording, operation), 0);
            assert_eq!(
                marker_count(&recording, crate::arm64::fp_minmax::UNDERFLOW_QUERY_ID),
                3
            );
            assert_eq!(marker_count(&recording, marker), 1);
            assert_eq!(writes_reg(&recording, 0), 1);
            assert!(std::ptr::eq(program_for(mnemonic).unwrap(), program));
        }

        let across8 = VecMock {
            ops: vec![vreg(0, 16), vreg(1, 128)],
            shape: (16, 8),
        };
        let recording = record_vec(&across8, "FMAXV", &FMAXV);
        assert_eq!(
            marker_count(&recording, crate::arm64::fp_minmax::UNDERFLOW_QUERY_ID),
            7,
            "the recursive FPReduce tree has one operation per internal node"
        );
    }

    /// Integer vector `NEG Vd.<T>` folds a per-lane negate (via the shared `Unary`
    /// template's `IsVector` branch), while scalar `NEG Xd, Xn` stays one op.
    #[test]
    fn neon_neg_folds_per_lane() {
        use architectura_core::UnOp;
        let neg = ARM64_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == "NEG")
            .expect("NEG entry");
        let negs = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::UnOp { op: UnOp::Neg, .. }))
                .count()
        };
        // `NEG Vd.4S, Vn.4S` → 4 lane negates.
        let vec_insn = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (32, 4),
        };
        assert_eq!(
            negs(&record_dyn(&vec_insn, neg)),
            4,
            "NEG.4S negates each lane"
        );
        // `NEG Vd.8H` → 8 lanes, same template.
        let vec8 = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128)],
            shape: (16, 8),
        };
        assert_eq!(negs(&record_dyn(&vec8, neg)), 8, "NEG.8H folds all 8 lanes");
        // Scalar: one negate (the `IsVector` branch is not taken).
        let scalar = MockInsn {
            ops: vec![xreg(0), xreg(1)],
            pred: None,
        };
        assert_eq!(
            negs(&record_dyn(&scalar, neg)),
            1,
            "scalar NEG is a single negate"
        );
    }

    /// Packed int↔FP converts (`SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU Vd.<T>`) fold one
    /// per-lane convert at the arrangement's element width, not one wide op.
    #[test]
    fn neon_converts_fold_per_lane() {
        let count = |rec: &ActionRecorder, want: &str| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, want))
                .count()
        };
        let vv = || vec![vreg(0, 128), vreg(1, 128)];
        for (mn, prog, name) in [
            ("SCVTF", &SCVTF, "sint.to_fp"),
            ("UCVTF", &UCVTF, "uint.to_fp"),
            ("FCVTZS", &FCVTZS, "fp.to_sint.rtz"),
            ("FCVTZU", &FCVTZU, "fp.to_uint.rtz"),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(count(&rec, name), 4, "{mn} .4S converts all 4 lanes");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the destination once");
        }
        // Scalar convert (no arrangement) stays a single op.
        let scalar = MockInsn {
            ops: vec![vreg(0, 32), vreg(1, 32)],
            pred: None,
        };
        assert_eq!(
            count(&record_prog(&scalar, "SCVTF", &SCVTF), "sint.to_fp"),
            1,
            "scalar SCVTF is one convert"
        );
    }

    #[test]
    fn vector_fp_width_converts_preserve_half_rules_rounding_and_state_boundaries() {
        use architectura_core::{
            OpaqueFaultBehavior, OpaqueIntrinsic, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
        };

        fn marker<'a>(recording: &'a ActionRecorder, name: &str) -> &'a OpaqueIntrinsic {
            recording
                .actions
                .iter()
                .filter_map(SemanticAction::intrinsic_descriptor)
                .find(|descriptor| descriptor.identity.name == name)
                .unwrap_or_else(|| panic!("missing {name}"))
        }

        let conversions = |recording: &ActionRecorder, name: &str| {
            recording
                .actions
                .iter()
                .filter(|action| intrinsic_named(action, name))
                .count()
        };
        let first_insert_base = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .find_map(|action| match action {
                    SemanticAction::Intrinsic {
                        descriptor, args, ..
                    } if descriptor.identity.name == "vec.insert" => args.first().cloned(),
                    _ => None,
                })
                .expect("one inserted result lane")
        };
        let zero_128 = |value: &ValueRef| match value {
            ValueRef::Imm {
                value: 0,
                bits: 128,
            } => true,
            ValueRef::WideImm { limbs, bits: 128 } => limbs.iter().all(|limb| *limb == 0),
            _ => false,
        };

        // FCVTL widens every selected source lane; FCVTL2 starts at the high
        // source half while still producing a complete 128-bit destination.
        for (mnemonic, program, shape, expected_lanes, marker_name) in [
            ("FCVTL", &FCVTL, (32, 4), 4, "aarch64.fcvtl.effects"),
            ("FCVTL2", &FCVTL2, (64, 2), 2, "aarch64.fcvtl2.effects"),
        ] {
            let recording = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128)],
                    shape,
                },
                mnemonic,
                program,
            );
            assert_eq!(conversions(&recording, "fp.convert"), expected_lanes);
            assert_eq!(writes_reg(&recording, 0), 1);
            assert!(zero_128(&first_insert_base(&recording)));
            assert!(marker(&recording, marker_name).volatile);
        }

        // Q=0 FCVTN starts from a full zero value: the active low half is
        // inserted and the physical upper 64 bits are therefore cleared.
        let low = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (16, 4),
            },
            "FCVTN",
            &FCVTN,
        );
        assert_eq!(conversions(&low, "fp.convert"), 4);
        assert!(zero_128(&first_insert_base(&low)));
        assert!(low.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0 && reg.bits == 128
        )));

        // FCVTN2 snapshots both operands before its sole write. Aliasing Vd/Vn
        // therefore preserves the old low 64 bits while source lanes are read
        // from that same pre-write value.
        let high = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(0, 128)],
                shape: (16, 8),
            },
            "FCVTN2",
            &FCVTN2,
        );
        assert_eq!(conversions(&high, "fp.convert"), 4);
        assert!(matches!(
            first_insert_base(&high),
            ValueRef::Reg(register) if register.id.cid == 0 && register.bits == 128
        ));
        assert_eq!(writes_reg(&high, 0), 1);

        // FCVTXN's portable value primitive is explicitly round-to-odd. The
        // scalar form selects clearing or merging the old destination's Q parent.
        let odd_low = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (32, 2),
            },
            "FCVTXN",
            &FCVTXN,
        );
        assert_eq!(conversions(&odd_low, "fp.convert.rto"), 2);
        assert!(zero_128(&first_insert_base(&odd_low)));
        let odd_high = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(0, 128)],
                shape: (32, 4),
            },
            "FCVTXN2",
            &FCVTXN2,
        );
        assert_eq!(conversions(&odd_high, "fp.convert.rto"), 2);
        assert!(matches!(
            first_insert_base(&odd_high),
            ValueRef::Reg(register) if register.id.cid == 0 && register.bits == 128
        ));

        // The scalar destination is S0 in the vector bank, where the decoder
        // places it: a 32-bit register in the GPR bank would take the
        // zero-extending X write contract instead of the S write.
        let s0 = OperandView::Register(RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 32));
        let d1 = OperandView::Register(RegisterDesc::physical(
            regmap::VEC_BASE + 1,
            regmap::ARCH,
            64,
        ));
        let scalar = MockInsn {
            ops: vec![s0, d1],
            pred: None,
        };
        let scalar = record_prog(&scalar, "FCVTXN", &FCVTXN);
        assert_eq!(conversions(&scalar, "fp.convert.rto"), 1);
        assert!(scalar.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id.cid == regmap::VEC_BASE && reg.bits == 128
        )));
        assert!(!scalar.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id.cid == regmap::VEC_BASE && reg.bits == 32
        )));

        // Every width-changing family names precisely FPCR read, FPSR clobber,
        // and an unknown fault edge instead of falling back to all-state opaque.
        for (recording, marker_name) in [
            (&low, "aarch64.fcvtn.effects"),
            (&high, "aarch64.fcvtn2.effects"),
            (&odd_low, "aarch64.fcvtxn.effects"),
            (&odd_high, "aarch64.fcvtxn2.effects"),
            (&scalar, "aarch64.fcvtxn.scalar.effects"),
        ] {
            let descriptor = marker(recording, marker_name);
            assert_eq!(descriptor.registers.len(), 2);
            assert!(descriptor.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPCR)
                    && effect.effect == OpaqueRegisterEffectKind::Read
            }));
            assert!(descriptor.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPSR)
                    && effect.effect == OpaqueRegisterEffectKind::ConservativeClobber
            }));
            assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
            assert!(descriptor.volatile);
        }
    }

    /// By-element `FMUL Vd.<T>, Vn.<T>, Vm.<Ts>[i]` broadcasts lane `i` of `Vm`
    /// across the vector before folding, so every lane multiplies by the *same*
    /// element — not the lane-by-lane `Vn[i]*Vm[i]` of the reg-reg form.
    #[test]
    fn neon_fmul_by_element_broadcasts_lane() {
        use architectura_core::FpOp;
        let muls = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::FpBinOp { op: FpOp::Mul, .. }))
                .count()
        };
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        // FMUL Vd.4S, Vn.4S, Vm.S[2] — op2 carries a lane index → broadcast path.
        let by_elem = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            lanes: vec![None, None, Some((32, 2))],
            shape: Some((32, 4)),
            width: 128,
        };
        let rec = record_lane(&by_elem, "FMUL", &FMUL);
        assert_eq!(muls(&rec), 4, "by-element FMUL still folds all 4 lanes");
        assert_eq!(
            writes_reg(&rec, 0),
            1,
            "by-element FMUL writes the destination once"
        );
        // The broadcast splats the extracted lane across 4 lanes (4 inserts) on top
        // of the 4 result inserts, so 8 total vs the reg-reg form's 4.
        assert_eq!(
            inserts(&rec),
            8,
            "by-element FMUL broadcasts the indexed lane"
        );

        // Reg-reg `FMUL Vd.4S, Vn.4S, Vm.4S` — no lane index, no broadcast.
        let vv = VecMock {
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            shape: (32, 4),
        };
        let rec = record_vec(&vv, "FMUL", &FMUL);
        assert_eq!(muls(&rec), 4, "reg-reg FMUL folds all 4 lanes");
        assert_eq!(inserts(&rec), 4, "reg-reg FMUL does not broadcast");
    }

    /// Vector FP compares (`FCMEQ`/`FCMGT`/`FCMGE`/`FCMLT`/`FCMLE Vd.<T>`) lower to
    /// Integer IEEE-encoding comparisons produce a per-lane FP mask.
    #[test]
    fn neon_fp_compares_mask_per_lane() {
        let count = |rec: &ActionRecorder, want: &str| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, want))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        for (mn, prog, pred) in [
            ("FCMEQ", &FCMEQ, "fp.cmp.oeq"),
            ("FCMGT", &FCMGT, "fp.cmp.ogt"),
            ("FCMGE", &FCMGE, "fp.cmp.oge"),
            ("FCMLT", &FCMLT, "fp.cmp.olt"),
            ("FCMLE", &FCMLE, "fp.cmp.ole"),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(
                count(&rec, pred),
                0,
                "{mn} .4S uses integer comparisons ({pred})"
            );
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the mask once");
        }

        let q0 = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 2),
            },
            "FCMEQ",
            &FCMEQ,
        );
        assert_eq!(
            q0.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2
        );
        assert!(q0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == 0 && reg.bits == 128
        )));
    }

    /// Vector `FMLA`/`FMLS Vd.<T>, Vn.<T>, Vm.<T>` fuse one multiply-add per lane
    /// (reading the accumulator `Vd`); `FMLS` negates `Vn` per lane first so the
    /// fused product is subtracted.
    #[test]
    fn neon_fmla_fmls_fold_per_lane() {
        let count = |rec: &ActionRecorder, want: &str| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, want))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "FMLA",
            &FMLA,
        );
        assert_eq!(count(&rec, "fp.fma"), 4, "FMLA fuses all 4 lanes");
        assert_eq!(count(&rec, "fp.neg"), 0, "FMLA does not negate");
        assert_eq!(count(&rec, "aarch64.fmla.effects"), 1);
        assert_eq!(writes_reg(&rec, 0), 1, "FMLA writes the accumulator once");
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "FMLS",
            &FMLS,
        );
        assert_eq!(count(&rec, "fp.fma"), 4, "FMLS fuses all 4 lanes");
        assert_eq!(count(&rec, "fp.neg"), 4, "FMLS negates Vn per lane");
        assert_eq!(count(&rec, "aarch64.fmls.effects"), 1);
        assert_eq!(writes_reg(&rec, 0), 1, "FMLS writes the accumulator once");

        for (mnemonic, program) in [("FMLA", &FMLA), ("FMLS", &FMLS)] {
            let q0 = record_vec(
                &VecMock {
                    ops: vvv(),
                    shape: (32, 2),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                q0.actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Convert {
                            kind: ConvertKind::Trunc,
                            to_bits: 64,
                            ..
                        }
                    ))
                    .count(),
                3,
                "{mnemonic} Q=0 reads active Vd/Vn/Vm extents"
            );
            assert!(q0.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Convert {
                    kind: ConvertKind::Zext,
                    to_bits: 128,
                    ..
                }
            )));
        }

        let by_element = LaneMock {
            ops: vvv(),
            lanes: vec![None, None, Some((32, 1))],
            shape: Some((32, 2)),
            width: 128,
        };
        let rec = record_lane(&by_element, "FMLA", &FMLA);
        assert_eq!(count(&rec, "fp.fma"), 2);
        assert_eq!(count(&rec, "aarch64.fmla.effects"), 1);
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2,
            "indexed Vm stays physical-width while active Vn/Vd are truncated"
        );

        let rec = record_lane(&by_element, "FMLS", &FMLS);
        assert_eq!(count(&rec, "fp.fma"), 2);
        assert_eq!(count(&rec, "fp.neg"), 2);
        assert_eq!(count(&rec, "aarch64.fmls.effects"), 1);
    }

    #[test]
    fn neon_fmulx_routes_normal_and_indexed_forms_through_mulx() {
        let mulx = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::FpBinOp { op: FpOp::MulX, .. }))
                .count()
        };
        let marker = |recording: &ActionRecorder| {
            recording
                .actions
                .iter()
                .filter(|action| intrinsic_named(action, "aarch64.fmulx.effects"))
                .count()
        };

        let normal = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 2),
            },
            "FMULX",
            &FMULX,
        );
        assert_eq!(mulx(&normal), 2);
        assert_eq!(marker(&normal), 1);

        let indexed = record_lane(
            &LaneMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                lanes: vec![None, None, Some((32, 3))],
                shape: Some((32, 4)),
                width: 128,
            },
            "FMULX",
            &FMULX,
        );
        assert_eq!(mulx(&indexed), 4);
        assert_eq!(marker(&indexed), 1);
        assert_eq!(
            indexed
                .actions
                .iter()
                .filter(|action| intrinsic_named(action, "vec.insert"))
                .count(),
            8,
            "indexed FMULX broadcasts one selected source lane"
        );
        assert!(std::ptr::eq(program_for("FMULX").unwrap(), &FMULX));
    }

    /// Directed FRINT forms retain distinct exception boundaries and use
    /// integer value graphs. Numeric modes are checked by the independent oracle.
    #[test]
    fn neon_frint_directed_rounding() {
        let count = |rec: &ActionRecorder, want: &str| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, want))
                .count()
        };
        let vv = || vec![vreg(0, 128), vreg(1, 128)];
        for (mn, prog, name) in [
            ("FRINTP", &FRINTP, "aarch64.frintp.effects"),
            ("FRINTM", &FRINTM, "aarch64.frintm.effects"),
            ("FRINTZ", &FRINTZ, "aarch64.frintz.effects"),
        ] {
            let rec = record_vec(
                &VecMock {
                    ops: vv(),
                    shape: (32, 4),
                },
                mn,
                prog,
            );
            assert_eq!(count(&rec, name), 1, "{mn} .4S rounds all 4 lanes ({name})");
            assert_eq!(writes_reg(&rec, 0), 1, "{mn} writes the destination once");
        }
        // Scalar `FRINTP Sd, Sn` stays one rounding op (not the vector fold).
        let rec = record_prog(
            &MockInsn {
                ops: vec![vreg(0, 32), vreg(1, 32)],
                pred: None,
            },
            "FRINTP",
            &FRINTP,
        );
        assert_eq!(
            count(&rec, "aarch64.frintp.effects"),
            1,
            "scalar FRINTP is one rounding"
        );
    }

    /// `FABD |a − b|` = FP subtract then absolute value, scalar or per-lane vector.
    #[test]
    fn neon_fabd_abs_difference() {
        use architectura_core::FpOp;
        let subs = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::FpBinOp { op: FpOp::Sub, .. }))
                .count()
        };
        let abss = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.abs"))
                .count()
        };
        // Vector `.4S`: 4 subtracts + 4 abs.
        let rec = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 4),
            },
            "FABD",
            &FABD,
        );
        assert_eq!(
            (subs(&rec), abss(&rec)),
            (4, 4),
            "FABD .4S folds |a-b| per lane"
        );
        assert_eq!(writes_reg(&rec, 0), 1, "FABD writes the destination once");

        let q0 = record_vec(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                shape: (32, 2),
            },
            "FABD",
            &FABD,
        );
        assert_eq!(
            q0.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::Convert {
                        kind: ConvertKind::Trunc,
                        to_bits: 64,
                        ..
                    }
                ))
                .count(),
            2
        );
        assert!(q0.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Convert {
                kind: ConvertKind::Zext,
                to_bits: 128,
                ..
            }
        )));
        // Scalar: one subtract + one abs.
        let rec = record_prog(
            &MockInsn {
                ops: vec![vreg(0, 32), vreg(1, 32), vreg(2, 32)],
                pred: None,
            },
            "FABD",
            &FABD,
        );
        assert_eq!((subs(&rec), abss(&rec)), (1, 1), "scalar FABD is one |a-b|");
    }

    /// `FMAXNM`/`FMINNM` define their value/NaN policy with integer graphs.
    #[test]
    fn neon_fmaxnm_fminnm_distinct() {
        use architectura_core::FpOp;
        let count = |rec: &ActionRecorder, want: FpOp| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::FpBinOp { op, .. } if *op == want))
                .count()
        };
        let vvv = || vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)];
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "FMAXNM",
            &FMAXNM,
        );
        assert_eq!(
            count(&rec, FpOp::MaxNm),
            0,
            "FMAXNM .4S uses integer graphs"
        );
        assert_eq!(count(&rec, FpOp::Max), 0, "FMAXNM is not FMAX");
        assert_eq!(writes_reg(&rec, 0), 1, "FMAXNM writes once");
        let rec = record_vec(
            &VecMock {
                ops: vvv(),
                shape: (32, 4),
            },
            "FMINNM",
            &FMINNM,
        );
        assert_eq!(
            count(&rec, FpOp::MinNm),
            0,
            "FMINNM .4S uses integer graphs"
        );
        assert_eq!(count(&rec, FpOp::Min), 0, "FMINNM is not FMIN");
        // Scalar `FMAXNM Sd, Sn, Sm` also uses integer graphs.
        let rec = record_prog(
            &MockInsn {
                ops: vec![vreg(0, 64), vreg(1, 64), vreg(2, 64)],
                pred: None,
            },
            "FMAXNM",
            &FMAXNM,
        );
        assert_eq!(
            count(&rec, FpOp::MaxNm),
            0,
            "scalar FMAXNM uses integer graphs"
        );
    }

    /// `CNT Vd.<T>, Vn.<T>` counts set bits per byte lane, via the shared `Unary`
    /// template's per-lane fold at 8-bit lanes.
    #[test]
    fn neon_cnt_popcount_per_byte() {
        use architectura_core::UnOp;
        let cnt = ARM64_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == "CNT")
            .expect("CNT entry");
        let pops = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        SemanticAction::UnOp {
                            op: UnOp::Popcnt,
                            ..
                        }
                    )
                })
                .count()
        };
        let rec = record_dyn(
            &VecMock {
                ops: vec![vreg(0, 64), vreg(1, 64)],
                shape: (8, 8),
            },
            cnt,
        );
        assert_eq!(pops(&rec), 8, "CNT .8B counts each of 8 byte lanes");
        let rec = record_dyn(
            &VecMock {
                ops: vec![vreg(0, 128), vreg(1, 128)],
                shape: (8, 16),
            },
            cnt,
        );
        assert_eq!(pops(&rec), 16, "CNT .16B counts all 16 byte lanes");
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn real_fixed_vector_fp_forms_route_to_verified_shadow_programs() {
        use crate::arm64::decode::{sem_index, Farm64Decoder};
        use architectura_core::{
            DecodeContext, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
        };

        let context = DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            EnabledFeatures::try_from_iter(
                (0..ARM64_MANIFEST.extensions.len()).map(|id| {
                    architectura_core::DecodeFeature(
                        u16::try_from(id).expect("test manifest is small"),
                    )
                }),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();

        let verify = |word: u32,
                      expected_mnemonic: &str,
                      expected_shape: Option<(u16, u16)>,
                      expected_lane: Option<(u16, u32)>| {
            let decoded = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context)
                .unwrap_or_else(|error| panic!("{word:08x} must decode: {error}"))
                .instruction;
            assert_eq!(
                decoded.instruction().mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08x}"
            );
            assert_eq!(decoded.vector_shape(), expected_shape, "{word:08x}");
            assert_eq!(decoded.operand_lane(2), expected_lane, "{word:08x}");
            let index = sem_index(decoded.instruction())
                .unwrap_or_else(|| panic!("{word:08x} must route to the semantic table"));
            let entry = &ARM64_SEMANTICS[usize::from(index.get())];
            assert_eq!(entry.mnemonic, expected_mnemonic, "{word:08x}");
            let program = program_for(expected_mnemonic).expect("shadow program");
            let verification = program
                .verify_for_insn(&decoded, entry)
                .unwrap_or_else(|error| panic!("{word:08x} verification failed: {error}"));
            assert!(verification.obligations.is_empty(), "{word:08x}");
        };

        // Every legal S/D fixed-width arrangement for all live vector rounding
        // and directed conversion mnemonics (LLVM MC 21 encodings). Half-precision
        // arithmetic/profile forms are deliberately outside this tranche.
        let families: &[(&str, [u32; 3])] = &[
            ("FRINTN", [0x0e21_8820, 0x4e21_8862, 0x4e61_88a4]),
            ("FRINTA", [0x2e21_8820, 0x6e21_8862, 0x6e61_88a4]),
            ("FRINTP", [0x0ea1_8820, 0x4ea1_8862, 0x4ee1_88a4]),
            ("FRINTM", [0x0e21_9820, 0x4e21_9862, 0x4e61_98a4]),
            ("FRINTZ", [0x0ea1_9820, 0x4ea1_9862, 0x4ee1_98a4]),
            ("FRINTI", [0x2ea1_9820, 0x6ea1_9862, 0x6ee1_98a4]),
            ("FRINTX", [0x2e21_9820, 0x6e21_9862, 0x6e61_98a4]),
            ("FRINT32X", [0x2e21_e820, 0x6e21_e862, 0x6e61_e8a4]),
            ("FRINT32Z", [0x0e21_e820, 0x4e21_e862, 0x4e61_e8a4]),
            ("FRINT64X", [0x2e21_f820, 0x6e21_f862, 0x6e61_f8a4]),
            ("FRINT64Z", [0x0e21_f820, 0x4e21_f862, 0x4e61_f8a4]),
            ("FCVTAS", [0x0e21_c820, 0x4e21_c862, 0x4e61_c8a4]),
            ("FCVTAU", [0x2e21_c820, 0x6e21_c862, 0x6e61_c8a4]),
            ("FCVTNS", [0x0e21_a820, 0x4e21_a862, 0x4e61_a8a4]),
            ("FCVTNU", [0x2e21_a820, 0x6e21_a862, 0x6e61_a8a4]),
            ("FCVTMS", [0x0e21_b820, 0x4e21_b862, 0x4e61_b8a4]),
            ("FCVTMU", [0x2e21_b820, 0x6e21_b862, 0x6e61_b8a4]),
            ("FCVTPS", [0x0ea1_a820, 0x4ea1_a862, 0x4ee1_a8a4]),
            ("FCVTPU", [0x2ea1_a820, 0x6ea1_a862, 0x6ee1_a8a4]),
            ("FCVTZS", [0x0ea1_b820, 0x4ea1_b862, 0x4ee1_b8a4]),
            ("FCVTZU", [0x2ea1_b820, 0x6ea1_b862, 0x6ee1_b8a4]),
            ("SCVTF", [0x0e21_d820, 0x4e21_d862, 0x4e61_d8a4]),
            ("UCVTF", [0x2e21_d820, 0x6e21_d862, 0x6e61_d8a4]),
        ];
        let shapes = [Some((32, 2)), Some((32, 4)), Some((64, 2))];
        for (mnemonic, words) in families {
            for (word, shape) in words.iter().copied().zip(shapes) {
                verify(word, mnemonic, shape, None);
            }
        }

        // Width-changing forms: low/high half, both H→S and S→D widening,
        // both S→H and D→S narrowing, vector round-to-odd, plus the live
        // scalar FCVTXN form (including its explicit Q-parent write).
        for (word, mnemonic, shape) in [
            (0x0e21_7820, "FCVTL", Some((32, 4))),
            (0x4e21_7862, "FCVTL2", Some((32, 4))),
            (0x0e61_78a4, "FCVTL", Some((64, 2))),
            (0x4e61_78e6, "FCVTL2", Some((64, 2))),
            (0x0e21_6928, "FCVTN", Some((16, 4))),
            (0x4e21_696a, "FCVTN2", Some((16, 8))),
            (0x0e61_69ac, "FCVTN", Some((32, 2))),
            (0x4e61_69ee, "FCVTN2", Some((32, 4))),
            (0x7e61_6a30, "FCVTXN", None),
            (0x2e61_6a72, "FCVTXN", Some((32, 2))),
            (0x6e61_6ab4, "FCVTXN2", Some((32, 4))),
        ] {
            verify(word, mnemonic, shape, None);
        }

        // FMUL/FMULX and FMLA/FMLS cover scalar-indexed, normal vector, and
        // vector-indexed S/D arrangements. Scalar indexed forms have no packed
        // vector shape, but the precise nonzero source lane must still select
        // the indexed program arm before the scalar/vector split.
        for (word, mnemonic, shape, lane) in [
            (0x5fa2_9820, "FMUL", None, Some((32, 3))),
            (0x5fc2_9820, "FMUL", None, Some((64, 1))),
            (0x7fa2_9820, "FMULX", None, Some((32, 3))),
            (0x7fc2_9820, "FMULX", None, Some((64, 1))),
            (0x5fa2_1820, "FMLA", None, Some((32, 3))),
            (0x5fc2_1820, "FMLA", None, Some((64, 1))),
            (0x5fa2_5820, "FMLS", None, Some((32, 3))),
            (0x5fc2_5820, "FMLS", None, Some((64, 1))),
            (0x5e22_dc20, "FMULX", None, None),
            (0x5e65_dc83, "FMULX", None, None),
            (0x0e28_dce6, "FMULX", Some((32, 2)), None),
            (0x4e2b_dd49, "FMULX", Some((32, 4)), None),
            (0x4e6e_ddac, "FMULX", Some((64, 2)), None),
            (0x2fb1_9a0f, "FMULX", Some((32, 2)), Some((32, 3))),
            (0x6f94_9a72, "FMULX", Some((32, 4)), Some((32, 2))),
            (0x6fd7_9ad5, "FMULX", Some((64, 2)), Some((64, 1))),
            (0x0e22_cc20, "FMLA", Some((32, 2)), None),
            (0x4e25_cc83, "FMLA", Some((32, 4)), None),
            (0x4e68_cce6, "FMLA", Some((64, 2)), None),
            (0x0fab_1949, "FMLA", Some((32, 2)), Some((32, 3))),
            (0x4f8e_19ac, "FMLA", Some((32, 4)), Some((32, 2))),
            (0x4fd1_1a0f, "FMLA", Some((64, 2)), Some((64, 1))),
            (0x0eb4_ce72, "FMLS", Some((32, 2)), None),
            (0x4eb7_ced5, "FMLS", Some((32, 4)), None),
            (0x4efa_cf38, "FMLS", Some((64, 2)), None),
            (0x0fbd_5b9b, "FMLS", Some((32, 2)), Some((32, 3))),
            (0x4f81_581e, "FMLS", Some((32, 4)), Some((32, 2))),
            (0x4fc4_5862, "FMLS", Some((64, 2)), Some((64, 1))),
        ] {
            verify(word, mnemonic, shape, lane);
        }
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn real_widen_narrow_forms_select_verified_shadow_programs() {
        use crate::arm64::decode::Farm64Decoder;
        use architectura_core::{
            DecodeContext, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
        };

        fn context() -> DecodeContext<NoDecodeState> {
            DecodeContext::for_manifest(
                &ARM64_MANIFEST,
                A64,
                EnabledFeatures::try_from_iter(
                    (0..ARM64_MANIFEST.extensions.len()).map(|id| {
                        architectura_core::DecodeFeature(
                            u16::try_from(id).expect("test manifest is small"),
                        )
                    }),
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
                NoDecodeState,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        }

        let forms = [
            (0x0e22_1020_u32, "SADDW", Some((16, 8)), None),
            (0x4e25_1083, "SADDW2", Some((16, 8)), None),
            (0x2e68_10e6, "UADDW", Some((32, 4)), None),
            (0x6eab_1149, "UADDW2", Some((64, 2)), None),
            (0x0e2e_31ac, "SSUBW", Some((16, 8)), None),
            (0x4e71_320f, "SSUBW2", Some((32, 4)), None),
            (0x2e74_3272, "USUBW", Some((32, 4)), None),
            (0x6eb7_32d5, "USUBW2", Some((64, 2)), None),
            (0x0e22_4020, "ADDHN", Some((8, 8)), None),
            (0x4e25_4083, "ADDHN2", Some((8, 16)), None),
            (0x0e68_60e6, "SUBHN", Some((16, 4)), None),
            (0x4e6b_6149, "SUBHN2", Some((16, 8)), None),
            (0x2eae_41ac, "RADDHN", Some((32, 2)), None),
            (0x6eb1_420f, "RADDHN2", Some((32, 4)), None),
            (0x2e34_6272, "RSUBHN", Some((8, 8)), None),
            (0x6e37_62d5, "RSUBHN2", Some((8, 16)), None),
            (0x0e21_4820, "SQXTN", Some((8, 8)), None),
            (0x4e21_4862, "SQXTN2", Some((8, 16)), None),
            (0x2e61_48a4, "UQXTN", Some((16, 4)), None),
            (0x6e61_48e6, "UQXTN2", Some((16, 8)), None),
            (0x2ea1_2928, "SQXTUN", Some((32, 2)), None),
            (0x6ea1_296a, "SQXTUN2", Some((32, 4)), None),
            (0x5e21_49ac, "SQXTN", None, None),
            (0x7e61_49ee, "UQXTN", None, None),
            (0x7ea1_2a30, "SQXTUN", None, None),
            (0x0e22_c020, "SMULL", Some((16, 8)), None),
            (0x4e65_c083, "SMULL2", Some((32, 4)), None),
            (0x2ea8_c0e6, "UMULL", Some((64, 2)), None),
            (0x6e2b_c149, "UMULL2", Some((16, 8)), None),
            (0x0f72_a020, "SMULL", Some((32, 4)), Some((16, 3))),
            (0x4f65_a083, "SMULL2", Some((32, 4)), Some((16, 2))),
            (0x2fa8_a0e6, "UMULL", Some((64, 2)), Some((32, 1))),
            (0x6f7b_a149, "UMULL2", Some((32, 4)), Some((16, 3))),
            (0x9b2e_7dac, "SMULL", None, None),
            (0x9bb1_7e0f, "UMULL", None, None),
        ];

        for (word, expected_mnemonic, expected_shape, expected_lane) in forms {
            let decoded = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context())
                .unwrap_or_else(|error| panic!("{word:08x} must decode: {error}"))
                .instruction;
            assert_eq!(
                decoded.instruction().mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08x}"
            );
            assert_eq!(
                decoded.vector_shape(),
                expected_shape,
                "{expected_mnemonic}"
            );
            assert_eq!(
                decoded.operand_lane(2),
                expected_lane,
                "{expected_mnemonic}"
            );

            let program = program_for(expected_mnemonic).expect("shadow program");
            let entry = SemEntry::sem(
                expected_mnemonic,
                Pattern::Nop,
                OpKind::None,
                Default::default(),
            )
            .program(program);
            let verification = program
                .verify_for_insn(&decoded, &entry)
                .unwrap_or_else(|error| {
                    panic!("{expected_mnemonic}:{word:08x} verification failed: {error}")
                });
            assert!(
                verification.obligations.is_empty(),
                "{expected_mnemonic}:{word:08x}"
            );
        }
    }

    #[test]
    fn saturating_doubling_multiply_programs_expose_exact_effects_and_lane_provenance() {
        use architectura_core::{
            infer_program_effects, EffectCertainty, ProgramOperandEffect, ProgramOperandEffectKind,
            ProgramRegisterEffect, ProgramRegisterEffectKind, ProgramRegisterTarget,
        };

        let families: &[(&str, &SemProgram, bool)] = &[
            ("SQDMULH", &SQDMULH, false),
            ("SQRDMULH", &SQRDMULH, false),
            ("SQRDMLAH", &SQRDMLAH, true),
            ("SQRDMLSH", &SQRDMLSH, true),
            ("SQDMULL", &SQDMULL, false),
            ("SQDMULL2", &SQDMULL2, false),
            ("SQDMLAL", &SQDMLAL, true),
            ("SQDMLAL2", &SQDMLAL2, true),
            ("SQDMLSL", &SQDMLSL, true),
            ("SQDMLSL2", &SQDMLSL2, true),
        ];

        for &(mnemonic, program, reads_destination) in families {
            let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program);
            let effects = infer_program_effects(program, &entry)
                .unwrap_or_else(|error| panic!("{mnemonic} effect inference failed: {error}"));
            let operand = |index, kind| {
                effects.operand_effects.contains(&ProgramOperandEffect {
                    operand: index,
                    kind,
                    certainty: EffectCertainty::Always,
                })
            };
            assert!(
                operand(1, ProgramOperandEffectKind::ReadValue),
                "{mnemonic} left input"
            );
            assert!(
                operand(2, ProgramOperandEffectKind::ReadValue),
                "{mnemonic} right input"
            );
            assert!(
                operand(0, ProgramOperandEffectKind::WriteValue),
                "{mnemonic} destination write"
            );
            assert_eq!(
                operand(0, ProgramOperandEffectKind::ReadValue),
                reads_destination,
                "{mnemonic} destination role"
            );
            for kind in [
                ProgramRegisterEffectKind::Read,
                ProgramRegisterEffectKind::Write,
            ] {
                assert!(
                    effects.register_effects.contains(&ProgramRegisterEffect {
                        target: ProgramRegisterTarget::Slice(regmap::REG_FPSR),
                        kind,
                        certainty: EffectCertainty::Always,
                    }),
                    "{mnemonic} must expose sticky FPSR.QC state"
                );
            }
        }

        let indexed = LaneMock {
            ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
            lanes: vec![None, None, Some((16, 7))],
            shape: Some((16, 8)),
            width: 128,
        };
        let recording = record_lane(&indexed, "SQRDMLAH", &SQRDMLAH);
        assert_eq!(
            recording
                .actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::MulWideS,
                        ..
                    }
                ))
                .count(),
            8,
            "one exact signed widening product per lane"
        );
        assert_eq!(writes_reg(&recording, regmap::FPSR), 1);

        let instruction = recording
            .finish(ControlEffect::FallThrough)
            .expect("recorded indexed multiply-high program");
        let mut indexed_extracts = 0;
        let mut destination_lanes = [false; 8];
        let mut destination_writes = 0;
        for event in instruction.events() {
            let RecordedEventKind::Action(action) = &event.kind else {
                continue;
            };
            let Some(site) = event
                .semantic_site
                .and_then(|site| instruction.semantic_site(site))
            else {
                continue;
            };
            if intrinsic_named(action, "vec.extract")
                && matches!(
                    action.as_ref(),
                    SemanticAction::Intrinsic { args, .. }
                        if matches!(
                            args.first(),
                            Some(ValueRef::Reg(register)) if register.id.cid == 2
                        )
                )
            {
                assert_eq!(site.lane(), Some(7));
                indexed_extracts += 1;
            }
            if intrinsic_named(action, "vec.insert") {
                destination_lanes[usize::try_from(site.lane().expect("destination lane"))
                    .expect("small lane")] = true;
            }
            if matches!(action.as_ref(), SemanticAction::WriteReg { .. })
                && site.operand() == Some(SemanticOperandSite::new(0, SemanticOperandRole::Write))
            {
                destination_writes += 1;
            }
        }
        assert_eq!(
            indexed_extracts, 8,
            "indexed lane is broadcast to every product"
        );
        assert!(destination_lanes.into_iter().all(|seen| seen));
        assert_eq!(destination_writes, 1);

        for (mnemonic, program, accumulator_op) in [
            ("SQDMLAL", &SQDMLAL, architectura_core::BinOp::AddSatS),
            ("SQDMLSL", &SQDMLSL, architectura_core::BinOp::SubSatS),
        ] {
            let recording = record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), vreg(1, 128), vreg(2, 128)],
                    shape: (32, 4),
                },
                mnemonic,
                program,
            );
            assert_eq!(
                recording
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::BinOp { op, .. } if *op == accumulator_op
                    ))
                    .count(),
                4,
                "{mnemonic} has one independently saturating accumulator operation per lane"
            );
        }
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn real_saturating_doubling_multiply_forms_all_select_verified_programs() {
        use crate::arm64::decode::{sem_index, Farm64Decoder};
        use architectura_core::{
            DecodeContext, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
        };

        fn context() -> DecodeContext<NoDecodeState> {
            DecodeContext::for_manifest(
                &ARM64_MANIFEST,
                A64,
                EnabledFeatures::try_from_iter(
                    (0..ARM64_MANIFEST.extensions.len()).map(|id| {
                        architectura_core::DecodeFeature(
                            u16::try_from(id).expect("test manifest is small"),
                        )
                    }),
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
                NoDecodeState,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        }

        fn top(scalar: bool, by_element: bool) -> u32 {
            let base = if by_element { 0b01111 } else { 0b01110 };
            let base = if scalar { base | 0b10000 } else { base };
            (base << 24) | if scalar { 1 << 30 } else { 0 }
        }

        fn three_same(scalar: bool, q: u32, u: u32, size: u32, opcode: u32) -> u32 {
            (if scalar { 0 } else { q << 30 })
                | (u << 29)
                | top(scalar, false)
                | (size << 22)
                | (1 << 21)
                | (2 << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        }

        fn three_same_extra(scalar: bool, q: u32, size: u32, opcode: u32) -> u32 {
            (if scalar { 0 } else { q << 30 })
                | (1 << 29)
                | top(scalar, false)
                | (size << 22)
                | (2 << 16)
                | (opcode << 11)
                | (1 << 10)
                | (1 << 5)
        }

        fn three_different(scalar: bool, q: u32, size: u32, opcode: u32) -> u32 {
            (if scalar { 0 } else { q << 30 })
                | top(scalar, false)
                | (size << 22)
                | (1 << 21)
                | (2 << 16)
                | (opcode << 12)
                | (1 << 5)
        }

        fn by_element(scalar: bool, q: u32, u: u32, size: u32, opcode: u32, index: u32) -> u32 {
            let (vm, h, l, m) = match size {
                1 => (15, (index >> 2) & 1, (index >> 1) & 1, index & 1),
                2 => (31, (index >> 1) & 1, index & 1, 1),
                _ => unreachable!("only H/S indexed forms are architectural"),
            };
            (if scalar { 0 } else { q << 30 })
                | (u << 29)
                | top(scalar, true)
                | (size << 22)
                | (l << 21)
                | (m << 20)
                | ((vm & 15) << 16)
                | (opcode << 12)
                | (h << 11)
                | (1 << 5)
        }

        let mut forms = Vec::new();

        for (mnemonic, u, indexed_opcode) in [("SQDMULH", 0, 0b1100), ("SQRDMULH", 1, 0b1101)] {
            for size in [1_u32, 2] {
                let elem_bits = 8_u16 << size;
                forms.push((three_same(true, 0, u, size, 0b10110), mnemonic, None, None));
                forms.push((
                    by_element(
                        true,
                        0,
                        0,
                        size,
                        indexed_opcode,
                        if size == 1 { 7 } else { 3 },
                    ),
                    mnemonic,
                    None,
                    Some((elem_bits, if size == 1 { 7 } else { 3 })),
                ));
                for q in [0_u32, 1] {
                    let shape = Some((elem_bits, (64_u16 << q) / elem_bits));
                    forms.push((
                        three_same(false, q, u, size, 0b10110),
                        mnemonic,
                        shape,
                        None,
                    ));
                    forms.push((
                        by_element(
                            false,
                            q,
                            0,
                            size,
                            indexed_opcode,
                            if size == 1 { 7 } else { 3 },
                        ),
                        mnemonic,
                        shape,
                        Some((elem_bits, if size == 1 { 7 } else { 3 })),
                    ));
                }
            }
        }

        for (mnemonic, normal_opcode, indexed_opcode) in
            [("SQRDMLAH", 0b10000, 0b1101), ("SQRDMLSH", 0b10001, 0b1111)]
        {
            for size in [1_u32, 2] {
                let elem_bits = 8_u16 << size;
                forms.push((
                    three_same_extra(true, 0, size, normal_opcode),
                    mnemonic,
                    None,
                    None,
                ));
                forms.push((
                    by_element(
                        true,
                        0,
                        1,
                        size,
                        indexed_opcode,
                        if size == 1 { 7 } else { 3 },
                    ),
                    mnemonic,
                    None,
                    Some((elem_bits, if size == 1 { 7 } else { 3 })),
                ));
                for q in [0_u32, 1] {
                    let shape = Some((elem_bits, (64_u16 << q) / elem_bits));
                    forms.push((
                        three_same_extra(false, q, size, normal_opcode),
                        mnemonic,
                        shape,
                        None,
                    ));
                    forms.push((
                        by_element(
                            false,
                            q,
                            1,
                            size,
                            indexed_opcode,
                            if size == 1 { 7 } else { 3 },
                        ),
                        mnemonic,
                        shape,
                        Some((elem_bits, if size == 1 { 7 } else { 3 })),
                    ));
                }
            }
        }

        for (base, high, normal_opcode, indexed_opcode) in [
            ("SQDMULL", "SQDMULL2", 0b1101, 0b1011),
            ("SQDMLAL", "SQDMLAL2", 0b1001, 0b0011),
            ("SQDMLSL", "SQDMLSL2", 0b1011, 0b0111),
        ] {
            for size in [1_u32, 2] {
                let narrow_bits = 8_u16 << size;
                let wide_shape = Some((narrow_bits * 2, 128 / (narrow_bits * 2)));
                let lane = Some((narrow_bits, if size == 1 { 7 } else { 3 }));
                forms.push((
                    three_different(true, 0, size, normal_opcode),
                    base,
                    None,
                    None,
                ));
                forms.push((
                    by_element(
                        true,
                        0,
                        0,
                        size,
                        indexed_opcode,
                        if size == 1 { 7 } else { 3 },
                    ),
                    base,
                    None,
                    lane,
                ));
                forms.push((
                    three_different(false, 0, size, normal_opcode),
                    base,
                    wide_shape,
                    None,
                ));
                forms.push((
                    three_different(false, 1, size, normal_opcode),
                    high,
                    wide_shape,
                    None,
                ));
                forms.push((
                    by_element(
                        false,
                        0,
                        0,
                        size,
                        indexed_opcode,
                        if size == 1 { 7 } else { 3 },
                    ),
                    base,
                    wide_shape,
                    lane,
                ));
                forms.push((
                    by_element(
                        false,
                        1,
                        0,
                        size,
                        indexed_opcode,
                        if size == 1 { 7 } else { 3 },
                    ),
                    high,
                    wide_shape,
                    lane,
                ));
            }
        }

        assert_eq!(forms.len(), 84, "every legal fixed-width form class");
        for (word, expected_mnemonic, expected_shape, expected_lane) in forms {
            let decoded = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context())
                .unwrap_or_else(|error| panic!("{word:08x} must decode: {error}"))
                .instruction;
            assert_eq!(
                decoded.instruction().mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08x}"
            );
            assert_eq!(decoded.vector_shape(), expected_shape, "{word:08x}");
            assert_eq!(decoded.operand_lane(2), expected_lane, "{word:08x}");
            let index = sem_index(decoded.instruction())
                .unwrap_or_else(|| panic!("{word:08x} must route to the semantic table"));
            let entry = &ARM64_SEMANTICS[usize::from(index.get())];
            assert_eq!(entry.mnemonic, expected_mnemonic, "{word:08x}");
            let program = program_for(expected_mnemonic).expect("shadow program");
            let verification = program
                .verify_for_insn(&decoded, entry)
                .unwrap_or_else(|error| panic!("{word:08x} verification failed: {error}"));
            assert!(verification.obligations.is_empty(), "{word:08x}");
        }
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn real_tbl_tbx_forms_cover_both_q_sizes_and_every_table_arity() {
        use crate::arm64::decode::{sem_index, Farm64Decoder};
        use architectura_core::{
            DecodeContext, Decoder, EnabledFeatures, NoDecodeState, OperandView, ResourceLimits,
        };

        fn context() -> DecodeContext<NoDecodeState> {
            DecodeContext::for_manifest(
                &ARM64_MANIFEST,
                A64,
                EnabledFeatures::try_from_iter(
                    (0..ARM64_MANIFEST.extensions.len()).map(|id| {
                        architectura_core::DecodeFeature(
                            u16::try_from(id).expect("test manifest is small"),
                        )
                    }),
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
                NoDecodeState,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        }

        // Use V30 as the list base so the longer lists exercise architectural
        // wraparound through V31,V0,V1. V29/V28 keep destination and indices
        // distinct in the real-form admission test; aliasing is covered by the
        // independent concrete oracle.
        for q in [0_u32, 1] {
            for (op, expected_mnemonic) in [(0_u32, "TBL"), (1, "TBX")] {
                for table_len in 1_u32..=4 {
                    let word = (q << 30)
                        | (0b001110 << 24)
                        | (28 << 16)
                        | ((table_len - 1) << 13)
                        | (op << 12)
                        | (30 << 5)
                        | 29;
                    let decoded = Farm64Decoder
                        .decode(&word.to_le_bytes(), 0x1000, &context())
                        .unwrap_or_else(|error| panic!("{word:08x} must decode: {error}"))
                        .instruction;
                    assert_eq!(
                        decoded.instruction().mnemonic().name().to_uppercase(),
                        expected_mnemonic,
                        "{word:08x}"
                    );
                    assert_eq!(
                        decoded.vector_shape(),
                        Some((8, if q == 0 { 8 } else { 16 })),
                        "{word:08x}"
                    );
                    assert!(matches!(
                        decoded.operand(0),
                        OperandView::Register(register) if register.bits == 128
                    ));
                    assert!(matches!(
                        decoded.operand(2),
                        OperandView::Register(register) if register.bits == 128
                    ));
                    let OperandView::MultiReg(registers) = decoded.operand(1) else {
                        panic!("{word:08x} must retain its table register list")
                    };
                    assert_eq!(registers.len(), table_len as usize, "{word:08x}");
                    assert!(registers.iter().all(|register| register.bits == 128));

                    let index = sem_index(decoded.instruction())
                        .unwrap_or_else(|| panic!("{word:08x} must route to the semantic table"));
                    let entry = &ARM64_SEMANTICS[usize::from(index.get())];
                    assert_eq!(entry.mnemonic, expected_mnemonic);
                    let program = program_for(expected_mnemonic).expect("shadow program");
                    let verification = program
                        .verify_for_insn(&decoded, entry)
                        .unwrap_or_else(|error| panic!("{word:08x} verification failed: {error}"));
                    assert!(verification.obligations.is_empty(), "{word:08x}");
                }
            }
        }
    }

    #[test]
    fn tbl_tbx_expansion_retains_operand_and_lane_provenance() {
        fn recorded(
            mnemonic: &'static str,
            program: &'static SemProgram,
        ) -> crate::record::RecordedInstruction {
            record_vec(
                &VecMock {
                    ops: vec![vreg(0, 128), multireg(&[1, 2, 3, 4], 128), vreg(5, 128)],
                    shape: (8, 8),
                },
                mnemonic,
                program,
            )
            .finish(ControlEffect::FallThrough)
            .unwrap()
        }

        for (mnemonic, program, expect_merge_reads) in [("TBL", &TBL, false), ("TBX", &TBX, true)] {
            let instruction = recorded(mnemonic, program);
            let mut index_extracts = [0_u8; 8];
            let mut merge_extracts = [0_u8; 8];
            let mut table_lanes = [false; 8];
            let mut destination_inserts = [0_u8; 8];
            let mut whole_destination_writes = 0;

            for event in instruction.events() {
                let RecordedEventKind::Action(action) = &event.kind else {
                    continue;
                };
                let Some(site) = event
                    .semantic_site
                    .and_then(|site| instruction.semantic_site(site))
                else {
                    continue;
                };
                let operand = site.operand();
                let lane = site.lane().and_then(|lane| usize::try_from(lane).ok());

                if intrinsic_named(action, "vec.extract") {
                    if operand == Some(SemanticOperandSite::new(2, SemanticOperandRole::Read)) {
                        index_extracts[lane.expect("index extract lane")] += 1;
                    }
                    if operand == Some(SemanticOperandSite::new(0, SemanticOperandRole::Read)) {
                        merge_extracts[lane.expect("merge extract lane")] += 1;
                    }
                }
                if operand == Some(SemanticOperandSite::new(1, SemanticOperandRole::Read)) {
                    table_lanes[lane.expect("table lookup lane")] = true;
                }
                if intrinsic_named(action, "vec.insert")
                    && operand == Some(SemanticOperandSite::new(0, SemanticOperandRole::Write))
                {
                    destination_inserts[lane.expect("destination insert lane")] += 1;
                }
                if matches!(action.as_ref(), SemanticAction::WriteReg { .. })
                    && operand == Some(SemanticOperandSite::new(0, SemanticOperandRole::Write))
                    && site.lane().is_none()
                {
                    whole_destination_writes += 1;
                }
            }

            assert_eq!(index_extracts, [1; 8], "{mnemonic} index provenance");
            assert!(table_lanes.into_iter().all(|seen| seen), "{mnemonic}");
            assert_eq!(destination_inserts, [1; 8], "{mnemonic} write lanes");
            assert_eq!(whole_destination_writes, 1, "{mnemonic}");
            assert_eq!(
                merge_extracts,
                if expect_merge_reads { [1; 8] } else { [0; 8] },
                "{mnemonic} destination merge provenance"
            );
        }
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn real_extended_crypto_forms_are_fixed_128_bit_and_verify() {
        use crate::arm64::decode::{sem_index, Farm64Decoder};
        use crate::arm64::decoded_profile::{classify_decoded_form, DecodedFormProfile};
        use architectura_core::{
            DecodeContext, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
        };

        fn context() -> DecodeContext<NoDecodeState> {
            DecodeContext::for_manifest(
                &ARM64_MANIFEST,
                A64,
                EnabledFeatures::try_from_iter(
                    (0..ARM64_MANIFEST.extensions.len()).map(|id| {
                        architectura_core::DecodeFeature(
                            u16::try_from(id).expect("test manifest is small"),
                        )
                    }),
                    &ResourceLimits::STANDARD,
                )
                .expect("all manifest features fit resource limits"),
                NoDecodeState,
                &ResourceLimits::STANDARD,
            )
            .expect("A64 decode context")
        }

        let forms = [
            (0xce6a_81de_u32, "SHA512H", (64, 2), None),
            (0xce6f_841e, "SHA512H2", (64, 2), None),
            (0xcec0_80ca, "SHA512SU0", (64, 2), None),
            (0xce65_88cd, "SHA512SU1", (64, 2), None),
            (0xce0b_75e2, "EOR3", (8, 16), None),
            (0xce38_2e9a, "BCAX", (8, 16), None),
            (0xce64_8df2, "RAX1", (64, 2), None),
            (0xce8f_cba8, "XAR", (64, 2), None),
            (0xce4e_66e1, "SM3SS1", (32, 4), None),
            (0xce5f_b3f5, "SM3TT1A", (32, 4), Some((32, 3))),
            (0xce43_a604, "SM3TT1B", (32, 4), Some((32, 2))),
            (0xce53_9ac3, "SM3TT2A", (32, 4), Some((32, 1))),
            (0xce5a_ace4, "SM3TT2B", (32, 4), Some((32, 2))),
            (0xce7a_c007, "SM3PARTW1", (32, 4), None),
            (0xce64_c528, "SM3PARTW2", (32, 4), None),
            (0xcec0_84d8, "SM4E", (32, 4), None),
            (0xce7e_ca16, "SM4EKEY", (32, 4), None),
        ];

        for (word, expected_mnemonic, expected_shape, expected_lane) in forms {
            let decoded = Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &context())
                .unwrap_or_else(|error| panic!("{word:08x} must decode: {error}"))
                .instruction;
            assert_eq!(
                decoded.instruction().mnemonic().name().to_uppercase(),
                expected_mnemonic,
                "{word:08x}"
            );
            assert_eq!(
                classify_decoded_form(decoded.instruction()),
                DecodedFormProfile::FixedWidth,
                "{expected_mnemonic}:{word:08x} profile admission"
            );
            assert_eq!(decoded.vector_shape(), Some(expected_shape), "{word:08x}");
            assert_eq!(decoded.operand_lane(2), expected_lane, "{word:08x}");

            for operand_index in 0..decoded.operand_count() {
                if let OperandView::Register(register) = decoded.operand(operand_index) {
                    assert_eq!(
                        register.bits, 128,
                        "{expected_mnemonic}:{word:08x} operand {operand_index} must retain the full physical V register"
                    );
                }
            }

            let program = program_for(expected_mnemonic).expect("crypto shadow program");
            let semantic_index = sem_index(decoded.instruction())
                .unwrap_or_else(|| panic!("{expected_mnemonic}:{word:08x} production mapping"));
            let entry = &ARM64_SEMANTICS[usize::from(semantic_index.get())];
            assert_eq!(
                entry.mnemonic, expected_mnemonic,
                "{expected_mnemonic}:{word:08x} indexed table row"
            );
            let verification = program
                .verify_for_insn(&decoded, entry)
                .unwrap_or_else(|error| {
                    panic!("{expected_mnemonic}:{word:08x} verification failed: {error}")
                });
            assert!(
                verification.obligations.is_empty(),
                "{expected_mnemonic}:{word:08x} left backend obligations"
            );
        }
    }
}
