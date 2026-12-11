//! Micro-op programs for x86 — the *data* form of instruction semantics that the
//! [`architectura_core::vm`] interpreter runs. These prove the proposal's claim: an L1
//! pattern/template (`DIV`, with guarded #DE faults, an
//! emit-time 8-bit special case, and architecturally-undefined flags), and a
//! multi-output op (`CPUID`) all express as `const` data — no Rust handler.
//!
//! An entry opts into the data path with `.program(&PROG)`; dispatch then runs the
//! interpreter instead of the pattern/handler. See the `vm_tests` below, which
//! prove migrated generated programs retain the behavior of their former
//! handwritten routes.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
pub(crate) mod generated_choices_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/choices_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_xlat_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/xlat_programs.rs"));
}

// AVX512-FP16 (binary16) routes, generated from `semantics/x86/fp16.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fp16_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/fp16_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_push_pop_all_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/push_pop_all_programs.rs"));
}

// Every `generated_*` module below includes the Rust that `build.rs` renders
// from `semantics/x86/*.asem` into `OUT_DIR`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_opmask_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/opmask_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_opmask_q_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/opmask_q_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_opmask_test_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/opmask_test_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_opmask_moves_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/opmask_moves_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_mask_compare_test_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_mask_compare_test_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_vnni_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_vnni_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_vex_extensions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_vex_extensions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_ifma_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_ifma_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_permute_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_permute_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_bit_permute_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_bit_permute_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_legacy_permute_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_legacy_permute_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_xadd_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/xadd_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_compare_exchange_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/compare_exchange_programs.rs"
    ));
}
pub use generated_compare_exchange_programs::{CMPXCHG, CMPXCHG16B, CMPXCHG8B};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_rmw_mem_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/atomic_rmw_mem_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_xchg_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/atomic_xchg_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_alu_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/atomic_alu_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_carry_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/atomic_carry_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_bitops_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/atomic_bitops_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_compare_exchange_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/atomic_compare_exchange_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_atomic_compare_exchange_wide_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/atomic_compare_exchange_wide_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_transitions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/system_transitions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_state_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/system_state_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_msr_list_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/msr_list_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_msr_imm_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/apx_msr_imm_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cet_shadow_stack_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/cet_shadow_stack_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cet_ibt_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/cet_ibt_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_control_traps_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/control_traps_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_memory_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/system_memory_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vzero_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/vzero_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bmi2_shift_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bmi2_shift_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bit_count_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bit_count_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bls_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bls_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_andn_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/andn_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bit_scan_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bit_scan_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bit_extract_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bit_extract_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_mulx_adx_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/mulx_adx_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_comis_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/comis_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vbroadcastss_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/vbroadcastss_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_control_misc_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/control_misc_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_tbm_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/tbm_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_xop_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/xop_programs.rs"));
}

// Knights Corner (MVEX and KNC VEX) routes, generated from
// `semantics/x86/knc_*.asem`. Every KNC row is named `KNC_<MNEMONIC>`, so
// `knc_program_for` is the whole dispatch for that prefix.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_int_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_int_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_scalar_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_scalar_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_gather_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_gather_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_fp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_fp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_fp_special_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_fp_special_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_convert_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_convert_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_knc_move_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_move_programs.rs"));
}

fn knc_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    generated_knc_int_programs::program_for(mnemonic)
        .or_else(|| generated_knc_scalar_programs::program_for(mnemonic))
        .or_else(|| generated_knc_gather_programs::program_for(mnemonic))
        .or_else(|| generated_knc_fp_programs::program_for(mnemonic))
        .or_else(|| generated_knc_fp_special_programs::program_for(mnemonic))
        .or_else(|| generated_knc_convert_programs::program_for(mnemonic))
        .or_else(|| generated_knc_move_programs::program_for(mnemonic))
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_kshift_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/kshift_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_kunpck_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/kunpck_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_execution_hints_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/execution_hints_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_hardware_rng_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/hardware_rng_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_timestamp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/timestamp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fences_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/fences_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_mxcsr_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/mxcsr_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_flag_control_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/flag_control_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_leave_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/leave_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_flag_transfer_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/flag_transfer_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_sign_extend_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/sign_extend_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_int_basic_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/packed_int_basic_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_mul_low_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_mul_low_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_mulhi_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_mulhi_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_int_sat_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_int_sat_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_logic_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_logic_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_fp_binary_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_fp_binary_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_conversions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_conversions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_conversions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/packed_conversions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fp_compare_family_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/fp_compare_family_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fp_lane_special_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/fp_lane_special_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_lane_gpr_insert_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/lane_gpr_insert_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_fp_binary_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/packed_fp_binary_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fp_sqrt_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/fp_sqrt_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_shift_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_shift_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_logic_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_logic_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_mul_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_mul_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_mul_extensions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_mul_extensions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_ternary_logic_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_ternary_logic_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_shuffles_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_shuffles_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vex_scalar_fp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/vex_scalar_fp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx512_conflict_broadcast_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx512_conflict_broadcast_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx512_knights_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx512_knights_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_special_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_special_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_ssse3_packed_arith_special_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/ssse3_packed_arith_special_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx512_blend_broadcast_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx512_blend_broadcast_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_half_moves_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_half_moves_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_128_insert_extract_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_128_insert_extract_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_variable_shift_abs_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_variable_shift_abs_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_wide_fp_conversions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/wide_fp_conversions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_polynomial_crypto_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/polynomial_crypto_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_masked_moves_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_masked_moves_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_compress_expand_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_compress_expand_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_fixed_shifts_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_fixed_shifts_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_unsigned_dword_fp_conversions_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/unsigned_dword_fp_conversions_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_gfni_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/gfni_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_pcmpstr_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/pcmpstr_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_string_ops_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/string_ops_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_int_basic_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_int_basic_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_int_minmax_compare_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_int_minmax_compare_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_int_sat_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_int_sat_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vector_broadcast_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/vector_broadcast_programs.rs"
    ));
}

// PUSHF/POPF stack-image semantics are generated from `semantics/x86/flags_stack.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_flags_stack_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/flags_stack_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_compare_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_compare_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_ptest_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/ptest_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_lane_extract_insert_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/lane_extract_insert_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_extend_sse_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/packed_extend_sse_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_extend_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_extend_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_packed_fp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_packed_fp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_fma_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_fma_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_rotate_funnel_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_rotate_funnel_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_align_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_align_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_narrow_moves_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_narrow_moves_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_packed_unop_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/avx_packed_unop_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_masked_memory_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/masked_memory_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx_packed_fp_unary_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx_packed_fp_unary_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_punpck_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/punpck_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_unpack_fp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/unpack_fp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_blend_sse_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/blend_sse_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_palignr_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/palignr_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_shuf_fp_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/shuf_fp_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_extractps_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/extractps_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_plain_moves_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/plain_moves_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_gpr_core_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/scalar_gpr_core_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_alu_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/scalar_alu_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_alu_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/apx_alu_programs.rs"));
}

pub(super) fn rex2_activation_program() -> &'static SemProgram {
    &generated_apx_alu_programs::REX2_ACTIVATION
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_shifts_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/apx_shifts_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_mul_div_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/apx_mul_div_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_imul_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/apx_imul_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_movrs_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/movrs_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_conditional_compare_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/apx_conditional_compare_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_apx_conditional_move_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/apx_conditional_move_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_gpr_moves_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_gpr_moves_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_stack_push_pop_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/stack_push_pop_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_nop_family_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/nop_family_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_non_temporal_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/non_temporal_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_segmentation_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/segmentation_programs.rs"));
}

// Far CALL/JMP/RET semantics are generated from `semantics/x86/far_control.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_far_control_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/far_control_programs.rs"));
}

// The architectural-segmentation routes (`<MNEMONIC>.arch`) are generated from
// `semantics/x86/segmentation_arch.asem`; the lifter selects them under
// `SegmentationModel::Architectural` only.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_segmentation_arch_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/segmentation_arch_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_fred_return_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/fred_return_programs.rs"));
}

/// The program selected by architectural x86 mode (`"JMPF.arch"`, ...).
pub(crate) fn architectural_segmentation_program(route: &str) -> Option<&'static SemProgram> {
    generated_segmentation_arch_programs::program_for(route)
        .or_else(|| generated_fred_return_programs::program_for(route))
        .or_else(|| generated_system_state_programs::program_for(route))
        .or_else(|| generated_monitor_wait_programs::program_for(route))
        .or_else(|| generated_virtualization_programs::program_for(route))
        .or_else(|| generated_privileged_misc_programs::program_for(route))
        .or_else(|| generated_system_memory_programs::program_for(route))
        .or_else(|| generated_system_misc_remaining_programs::program_for(route))
        .or_else(|| generated_timestamp_programs::program_for(route))
        .or_else(|| generated_x87_exact_programs::program_for(route))
        .or_else(|| generated_secure_enclaves_programs::program_for(route))
}

// Near JMP and the Jcc condition family are generated from `semantics/x86/near_branch.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_near_branch_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/near_branch_programs.rs"));
}

// BCD adjustments and SALC are generated from `semantics/x86/bcd.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bcd_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bcd_programs.rs"));
}

// BOUND is generated from `semantics/x86/bound.asem`.
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_bound_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/bound_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_mpx_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/mpx_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_keylocker_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/keylocker_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_opmask_transfer_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/opmask_transfer_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_sse4a_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/sse4a_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cmpccxadd_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/cmpccxadd_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_conditional_move_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/conditional_move_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_movbe_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/movbe_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_mmx_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/mmx_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_pshuf_sse_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/pshuf_sse_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vextract_insert_blocks_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/vextract_insert_blocks_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_psign_sse_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/psign_sse_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_pack_sse_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/pack_sse_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_packed_avg_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/packed_avg_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_psadbw_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/psadbw_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_scalar_shifts_bitops_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/scalar_shifts_bitops_programs.rs"
    ));
}
pub use generated_scalar_shifts_bitops_programs::{BT, BTC, BTR, BTS};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_control_flow_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/control_flow_programs.rs"));
}
pub use generated_control_flow_programs::{CALL, RET};

/// Near `RET` (no immediate) for an emitter that re-emits the hardware RET and
/// therefore must not materialize its return-address load or stack release.
pub fn unmaterialized_return_program() -> &'static SemProgram {
    &generated_control_flow_programs::RET_UNMATERIALIZED
}

/// Near `CALL` for an emitter that re-emits the hardware CALL and therefore
/// must not materialize its return-address push or stack-pointer update.
pub fn unmaterialized_call_program() -> &'static SemProgram {
    &generated_control_flow_programs::CALL_UNMATERIALIZED
}

pub(crate) fn cet_near_program(
    mnemonic: &str,
    mpx: bool,
    policy: super::ShadowStackPolicy,
) -> Option<&'static SemProgram> {
    use super::ShadowStackPolicy::{Amd, Intel};
    use generated_control_flow_programs as control;

    match (mnemonic, mpx, policy) {
        ("CALL", false, Intel) => Some(&control::CALL_CET_INTEL),
        ("CALL", true, Intel) => Some(&control::CALL_CET_INTEL_MPX),
        ("RET", false, Intel) => Some(&control::RET_CET_INTEL),
        ("RET", true, Intel) => Some(&control::RET_CET_INTEL_MPX),
        ("CALL", false, Amd) => Some(&control::CALL_CET_AMD),
        ("CALL", true, Amd) => Some(&control::CALL_CET_AMD_MPX),
        ("RET", false, Amd) => Some(&control::RET_CET_AMD),
        ("RET", true, Amd) => Some(&control::RET_CET_AMD_MPX),
        _ => None,
    }
}

pub(crate) fn cet_ibt_endbr_program(mnemonic: &str) -> Option<&'static SemProgram> {
    match mnemonic {
        "ENDBR32" => Some(&generated_cet_ibt_programs::ENDBR32_IBT),
        "ENDBR64" => Some(&generated_cet_ibt_programs::ENDBR64_IBT),
        _ => None,
    }
}

pub(crate) fn cet_ibt_target_check_program() -> &'static SemProgram {
    &generated_cet_ibt_programs::CET_IBT_TARGET_CHECK
}

pub(crate) fn cet_ibt_near_program(
    mnemonic: &str,
    mpx: bool,
    shadow_stack: Option<super::ShadowStackPolicy>,
    notrack: bool,
) -> Option<&'static SemProgram> {
    use super::ShadowStackPolicy::{Amd, Intel};
    use generated_control_flow_programs as call;
    use generated_near_branch_programs as jump;

    let routes = match (mnemonic, mpx, shadow_stack) {
        ("CALL", false, Some(Intel)) => {
            [&call::CALL_CET_INTEL_IBT, &call::CALL_CET_INTEL_IBT_NOTRACK]
        }
        ("CALL", true, Some(Intel)) => [
            &call::CALL_CET_INTEL_MPX_IBT,
            &call::CALL_CET_INTEL_MPX_IBT_NOTRACK,
        ],
        ("CALL", false, Some(Amd)) => [&call::CALL_CET_AMD_IBT, &call::CALL_CET_AMD_IBT_NOTRACK],
        ("CALL", true, Some(Amd)) => [
            &call::CALL_CET_AMD_MPX_IBT,
            &call::CALL_CET_AMD_MPX_IBT_NOTRACK,
        ],
        ("CALL", false, None) => [&call::CALL_IBT, &call::CALL_IBT_NOTRACK],
        ("CALL", true, None) => [&call::CALL_MPX_IBT, &call::CALL_MPX_IBT_NOTRACK],
        ("JMP", false, _) => [&jump::JMP_IBT, &jump::JMP_IBT_NOTRACK],
        ("JMP", true, _) => [&jump::JMP_MPX_IBT, &jump::JMP_MPX_IBT_NOTRACK],
        _ => return None,
    };
    Some(routes[usize::from(notrack)])
}

pub(crate) fn architectural_near_program(mnemonic: &str, mpx: bool) -> Option<&'static SemProgram> {
    match (mnemonic, mpx) {
        ("CALL", false) => Some(&generated_control_flow_programs::CALL_ARCH),
        ("CALL", true) => Some(&generated_control_flow_programs::CALL_ARCH_MPX),
        ("RET", false) => Some(&generated_control_flow_programs::RET_ARCH),
        ("RET", true) => Some(&generated_control_flow_programs::RET_ARCH_MPX),
        ("JMP", false) => Some(&generated_near_branch_programs::JMP_ARCH),
        ("JMP", true) => Some(&generated_near_branch_programs::JMP_ARCH_MPX),
        ("Jcc", false) => Some(&generated_near_branch_programs::JCC_ARCH),
        ("Jcc", true) => Some(&generated_near_branch_programs::JCC_ARCH_MPX),
        ("JECXZ", _) => Some(&generated_control_flow_traps_programs::JECXZ_ARCH),
        ("JRCXZ", _) => Some(&generated_control_flow_traps_programs::JRCXZ_ARCH),
        ("LOOP", _) => Some(&generated_control_flow_programs::LOOP_ARCH),
        ("LOOPE", _) => Some(&generated_control_flow_programs::LOOPE_ARCH),
        ("LOOPNE", _) => Some(&generated_control_flow_programs::LOOPNE_ARCH),
        _ => None,
    }
}

pub(crate) fn mpx_state_program(mnemonic: &str) -> Option<&'static SemProgram> {
    match mnemonic {
        "CALL" => Some(&generated_control_flow_programs::CALL_MPX),
        "RET" => Some(&generated_control_flow_programs::RET_MPX),
        "JMP" => Some(&generated_near_branch_programs::JMP_MPX),
        "Jcc" => Some(&generated_near_branch_programs::JCC_MPX),
        "RDMSR" => Some(&generated_system_state_programs::RDMSR_MPX),
        "WRMSR" => Some(&generated_system_state_programs::WRMSR_MPX),
        "WRMSRNS" => Some(&generated_privileged_misc_programs::WRMSRNS_MPX),
        "RDMSRLIST" => Some(&generated_msr_list_programs::RDMSRLIST_MPX),
        "WRMSRLIST" => Some(&generated_msr_list_programs::WRMSRLIST_MPX),
        "XSETBV" => Some(&generated_system_state_programs::XSETBV_MPX),
        "MOV_TO_CR" => Some(&generated_system_state_programs::MOV_TO_CR_MPX),
        _ => None,
    }
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_control_flow_traps_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/control_flow_traps_programs.rs"
    ));
}
pub use generated_control_flow_traps_programs::INTO;

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_integer_arithmetic_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/integer_arithmetic_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_virtualization_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/virtualization_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_crypto_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/crypto_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_crypto_compact_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/crypto_compact_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_privileged_misc_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/privileged_misc_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_port_io_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/port_io_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_monitor_wait_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/monitor_wait_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_tsx_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/tsx_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cet_supervisor_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/cet_supervisor_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_user_interrupts_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/user_interrupts_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_secure_enclaves_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/secure_enclaves_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_sys_misc_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/sys_misc_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_amx_tile_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/amx_tile_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_avx512_fp_special_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/avx512_fp_special_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_vector_memory_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/vector_memory_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_misc_remaining_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/system_misc_remaining_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_x87_control_remaining_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/x87_control_remaining_programs.rs"
    ));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_x87_exact_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/x87_exact_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_padlock_rng_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/padlock_rng_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_zhaoxin_ccs_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/zhaoxin_ccs_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cyrix_system_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/cyrix_system_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_legacy_loadall_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/legacy_loadall_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_padlock_hash_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/padlock_hash_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_padlock_bignum_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/padlock_bignum_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_padlock_ace_programs {
    include!(concat!(env!("OUT_DIR"), "/x86/padlock_ace_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_undocumented_legacy_programs {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/undocumented_legacy_programs.rs"
    ));
}

/// VIA PadLock / Zhaoxin GMI, Cyrix/Geode/MediaGX, Centaur, obsolete 286/386,
/// Intel SCC `CL1INVMB`, undocumented Intel `RDUDBG`/`WRUDBG`, and 8086
/// `POP CS` routes. The bulk-crypto rows are structured opaque boundaries by
/// default and resolve to their exact `.ir` REP programs (one block per
/// iteration) under [`OpaqueExpansion::crypto`](architectura_core::OpaqueExpansion::crypto).
/// MONTMUL2 and XMODEXP have no `.ir` route: their arithmetic core stays
/// opaque in both arrangements (`semantics/x86/padlock_bignum.asem`).
fn vendor_program_for(
    mnemonic: &str,
    expansion: architectura_core::OpaqueExpansion,
) -> Option<&'static SemProgram> {
    type Lookup = fn(&str) -> Option<&'static SemProgram>;
    let (lookup, ir_route): (Lookup, Option<&'static str>) = match mnemonic {
        "CCS_HASH" => (
            generated_zhaoxin_ccs_programs::program_for,
            Some("CCS_HASH.ir"),
        ),
        "CCS_ENCRYPT" => (
            generated_zhaoxin_ccs_programs::program_for,
            Some("CCS_ENCRYPT.ir"),
        ),
        "XSHA1" => (
            generated_padlock_hash_programs::program_for,
            Some("XSHA1.ir"),
        ),
        "XSHA256" => (
            generated_padlock_hash_programs::program_for,
            Some("XSHA256.ir"),
        ),
        "XSHA512" => (
            generated_padlock_hash_programs::program_for,
            Some("XSHA512.ir"),
        ),
        "XCRYPTECB" => (
            generated_padlock_ace_programs::program_for,
            Some("XCRYPTECB.ir"),
        ),
        "XCRYPTCBC" => (
            generated_padlock_ace_programs::program_for,
            Some("XCRYPTCBC.ir"),
        ),
        "XCRYPTCTR" => (
            generated_padlock_ace_programs::program_for,
            Some("XCRYPTCTR.ir"),
        ),
        "XCRYPTCFB" => (
            generated_padlock_ace_programs::program_for,
            Some("XCRYPTCFB.ir"),
        ),
        "XCRYPTOFB" => (
            generated_padlock_ace_programs::program_for,
            Some("XCRYPTOFB.ir"),
        ),
        "XSHA512_ALT" => (
            generated_padlock_hash_programs::program_for,
            Some("XSHA512_ALT.ir"),
        ),
        "MONTMUL" => (
            generated_padlock_bignum_programs::program_for,
            Some("MONTMUL.ir"),
        ),
        "MONTMUL2" | "XMODEXP" => (generated_padlock_bignum_programs::program_for, None),
        _ => {
            return generated_padlock_rng_programs::program_for(mnemonic)
                .or_else(|| generated_cyrix_system_programs::program_for(mnemonic))
                .or_else(|| generated_legacy_loadall_programs::program_for(mnemonic))
                .or_else(|| generated_undocumented_legacy_programs::program_for(mnemonic));
        }
    };
    match ir_route {
        Some(route) if expansion.crypto => lookup(route),
        _ => lookup(mnemonic),
    }
}

pub use generated_avx512_blend_broadcast_programs::{
    VBLENDMPD, VBLENDMPS, VBROADCASTF32X4, VBROADCASTF32X8, VBROADCASTF64X2, VBROADCASTF64X4,
    VBROADCASTI32X4, VBROADCASTI32X8, VBROADCASTI64X2, VBROADCASTI64X4, VPBLENDMB, VPBLENDMD,
    VPBLENDMQ, VPBLENDMW,
};
pub use generated_avx512_conflict_broadcast_programs::{
    VPBROADCASTMB2Q, VPBROADCASTMW2D, VPCONFLICTD, VPCONFLICTQ,
};
pub use generated_avx_128_insert_extract_programs::{
    VEXTRACTF128, VEXTRACTI128, VINSERTF128, VINSERTI128,
};
pub use generated_avx_compress_expand_programs::{
    VPCOMPRESSB, VPCOMPRESSD, VPCOMPRESSQ, VPCOMPRESSW, VPEXPANDB, VPEXPANDD, VPEXPANDQ, VPEXPANDW,
};
pub use generated_avx_fixed_shifts_programs::{
    VPSLLD, VPSLLDQ, VPSLLQ, VPSLLW, VPSRAD, VPSRAQ, VPSRAW, VPSRLD, VPSRLDQ, VPSRLQ, VPSRLW,
};
pub use generated_avx_legacy_permute_programs::{
    VPERM2F128, VPERM2I128, VPERMD, VPERMPD, VPERMPS, VPERMQ,
};
pub use generated_avx_masked_moves_programs::{
    VMOVAPD, VMOVAPS, VMOVDQA32, VMOVDQA64, VMOVDQU16, VMOVDQU32, VMOVDQU64, VMOVDQU8, VMOVUPD,
    VMOVUPS,
};
pub use generated_avx_mul_extensions_programs::{
    PMULDQ, VPAVGB, VPAVGW, VPMULDQ, VPMULHUW, VPMULHW, VPMULUDQ, VPSADBW,
};
pub use generated_avx_shuffles_programs::{VPSHUFB, VPSHUFD, VPSHUFHW, VPSHUFLW};
pub use generated_avx_ternary_logic_programs::{VPTERNLOGD, VPTERNLOGQ};
pub use generated_avx_variable_shift_abs_programs::{
    VPABSB, VPABSD, VPABSW, VPSLLVD, VPSLLVQ, VPSRAVD, VPSRAVQ, VPSRLVD, VPSRLVQ,
};
pub use generated_fp_compare_family_programs::{
    CMPPD, CMPPS, CMPSD, CMPSS, VCMPPD, VCMPPS, VCMPSD, VCMPSS,
};
pub use generated_fp_lane_special_programs::{
    ADDSUBPD, ADDSUBPS, BLENDVPD, BLENDVPS, DPPD, DPPS, HADDPD, HADDPS, HSUBPD, HSUBPS, MOVDDUP,
    MOVSHDUP, MOVSLDUP, PBLENDVB, ROUNDPD, ROUNDPS, ROUNDSD, ROUNDSS, VADDSUBPD, VADDSUBPS,
    VBLENDVPD, VBLENDVPS, VDPPD, VDPPS, VHADDPD, VHADDPS, VHSUBPD, VHSUBPS, VMOVDDUP, VMOVSHDUP,
    VMOVSLDUP, VPBLENDVB, VROUNDPD, VROUNDPS, VROUNDSD, VROUNDSS, VTESTPD, VTESTPS,
};
pub use generated_gfni_programs::{
    GF2P8AFFINEINVQB, GF2P8AFFINEQB, GF2P8MULB, VGF2P8AFFINEINVQB, VGF2P8AFFINEQB, VGF2P8MULB,
};
pub use generated_lane_gpr_insert_programs::{
    INSERTPS, MOVMSKPD, MOVMSKPS, PMOVMSKB, VINSERTPS, VMOVMSKPD, VMOVMSKPS, VPMOVMSKB,
};
pub use generated_opmask_programs::{
    KADDB, KADDD, KADDW, KANDB, KANDD, KANDNB, KANDND, KANDNW, KANDW, KNOTB, KNOTD, KNOTW, KORB,
    KORD, KORW, KXNORB, KXNORD, KXNORW, KXORB, KXORD, KXORW,
};
pub use generated_opmask_q_programs::KANDNQ;
pub use generated_packed_conversions_programs::{
    CVTDQ2PD, CVTDQ2PS, CVTPD2DQ, CVTPD2PS, CVTPS2DQ, CVTPS2PD, CVTTPD2DQ, CVTTPS2DQ, VCVTDQ2PD,
    VCVTDQ2PS, VCVTPD2DQ, VCVTPD2PS, VCVTPS2DQ, VCVTPS2PD, VCVTTPD2DQ, VCVTTPS2DQ,
};
pub use generated_packed_special_programs::{
    MPSADBW, PHMINPOSUW, VDBPSADBW, VMPSADBW, VPHMINPOSUW,
};
pub use generated_pcmpstr_programs::{PCMPESTRI, PCMPESTRM, PCMPISTRI, PCMPISTRM};
pub use generated_polynomial_crypto_programs::{PCLMULQDQ, VPCLMULQDQ};
pub use generated_scalar_conversions_programs::{
    CVTSD2SI, CVTSD2SS, CVTSI2SD, CVTSI2SS, CVTSS2SD, CVTSS2SI, CVTTSD2SI, CVTTSS2SI, VCVTSD2SS,
    VCVTSD2USI, VCVTSI2SD, VCVTSI2SS, VCVTSS2SD, VCVTSS2USI, VCVTTSD2SI, VCVTTSD2USI, VCVTTSS2SI,
    VCVTTSS2USI, VCVTUSI2SD, VCVTUSI2SS,
};
pub use generated_scalar_half_moves_programs::{
    MOVD, MOVHLPS, MOVHPD, MOVHPS, MOVLHPS, MOVLPD, MOVLPS, MOVQ, MOVSD, MOVSS, VMOVD, VMOVHLPS,
    VMOVHPD, VMOVHPS, VMOVLHPS, VMOVLPD, VMOVLPS, VMOVQ, VMOVSD, VMOVSS,
};
pub use generated_ssse3_packed_arith_special_programs::{
    PHADDD, PHADDSW, PHADDW, PHSUBD, PHSUBSW, PHSUBW, PMADDUBSW, PMADDWD, PMULHRSW, PSHUFB,
    VPHADDD, VPHADDSW, VPHADDW, VPHSUBD, VPHSUBSW, VPHSUBW, VPMADDUBSW, VPMADDWD, VPMULHRSW,
};
pub use generated_string_ops_programs::{CMPS, LODS, MOVS, SCAS, STOS};
pub use generated_unsigned_dword_fp_conversions_programs::{
    VCVTPD2UDQ, VCVTPS2UDQ, VCVTTPD2UDQ, VCVTTPS2UDQ, VCVTUDQ2PD, VCVTUDQ2PS,
};
pub use generated_vex_scalar_fp_programs::{
    VADDSD, VADDSS, VDIVSD, VDIVSS, VMAXSD, VMAXSS, VMINSD, VMINSS, VMULSD, VMULSS, VSQRTSD,
    VSQRTSS, VSUBSD, VSUBSS,
};
pub use generated_wide_fp_conversions_programs::{
    VCVTPD2QQ, VCVTPD2UQQ, VCVTPH2PS, VCVTPS2PH, VCVTPS2QQ, VCVTPS2UQQ, VCVTQQ2PD, VCVTQQ2PS,
    VCVTTPD2QQ, VCVTTPD2UQQ, VCVTTPS2QQ, VCVTTPS2UQQ, VCVTUQQ2PD, VCVTUQQ2PS,
};
// Both of these modules were wired into `program_for` dispatch but never had their
// statics re-exported, so they were reachable by mnemonic and unreachable by name.
// `archsem-ref/tests/x86_avx512_bitops.rs` refers to them directly and had
// therefore never compiled.
pub use generated_avx_bit_permute_programs::{VPMULTISHIFTQB, VPSHUFBITQMB};
pub use generated_avx_rotate_funnel_programs::{
    VPROLD, VPROLQ, VPROLVD, VPROLVQ, VPRORD, VPRORQ, VPRORVD, VPRORVQ, VPSHLDD, VPSHLDQ, VPSHLDVD,
    VPSHLDVQ, VPSHLDVW, VPSHLDW, VPSHRDD, VPSHRDQ, VPSHRDVD, VPSHRDVQ, VPSHRDVW, VPSHRDW,
};
// The packed width-cast routes, also dispatch-only until now.
pub use generated_avx_extend_programs::{
    VPMOVSXBD, VPMOVSXBQ, VPMOVSXBW, VPMOVSXDQ, VPMOVSXWD, VPMOVSXWQ, VPMOVZXBD, VPMOVZXBQ,
    VPMOVZXDQ, VPMOVZXWD, VPMOVZXWQ,
};
// Same story: dispatch-reachable but not nameable, so the packed min/max
// programs had no way to be exercised directly by a test.
pub use generated_avx_int_minmax_compare_programs::{
    VPMAXSB, VPMAXSD, VPMAXSQ, VPMAXSW, VPMAXUB, VPMAXUD, VPMAXUQ, VPMAXUW, VPMINSB, VPMINSD,
    VPMINSQ, VPMINSW, VPMINUB, VPMINUD, VPMINUQ, VPMINUW,
};

use architectura_core::vm::SemProgram;

#[cfg(test)]
use architectura_core::vm::EffectSpec;
#[cfg(test)]
use architectura_core::vm::ImmExprRef::*;
#[cfg(test)]
use architectura_core::vm::MicroOpRef::*;
#[cfg(test)]
use architectura_core::{
    BinOp as Bin, ChoiceKinds, CmpOp, DeterminismClass, FaultClass, FaultKind, FaultTrigger,
    MemoryOrdering, ObservableFacets, OpaqueReasonCode, ProgressModel, RegisterId,
    TransactionModel,
};

#[cfg(test)]
use crate::x86::regmap::ARCH;

#[cfg(test)]
use architectura_core::vm::{AtomicEventSpec, FenceSpec, MemoryOrderingSource};
#[cfg(test)]
use architectura_core::{
    AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, ChoiceKind, ChoiceScope, FenceAccess,
    FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, ReservationAction,
};

#[cfg(test)]
const fn x86_atomic_event(memory_operand: u8) -> AtomicEventSpec {
    AtomicEventSpec::new(
        memory_operand,
        MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent),
        AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ),
        ReservationAction::None,
    )
}

#[cfg(test)]
const fn x86_fence(kind: FenceKind, ordering: MemoryOrdering, access: FenceAccess) -> FenceSpec {
    FenceSpec::Explicit(FenceRequest::new(
        kind,
        ordering,
        FenceScope::System,
        FenceDomain::FullSystem,
        access,
        FenceCompletion::CompleteAccesses,
    ))
}
#[path = "shift_rotate.rs"]
mod shift_rotate;
pub use shift_rotate::{RCL, RCR, ROL, ROR, SAR_RIGHT, SHLD_LEFT, SHL_LEFT, SHRD_RIGHT, SHR_RIGHT};

/// A named physical register identity.
#[cfg(test)]
const fn id(cid: u32) -> RegisterId {
    RegisterId::physical(cid, ARCH)
}
/// A named architectural system/control register identity.
#[cfg(test)]
const fn sys_id(cid: u32) -> RegisterId {
    RegisterId::system(cid, ARCH)
}

/// The mnemonic→program override table for the port. When present, the crate's
/// [`crate::x86::lift`] runs the interpreter instead of the `Native` Rust handler.
/// Programs are added here as families are ported and golden-tested.
///
/// AES/SHA stay compact opaque unless [`OpaqueExpansion::crypto`](architectura_core::OpaqueExpansion::crypto) is set;
/// SHA512/SM3/SM4/NE-CONVERT likewise stay compact unless that flag is set;
/// `FSIN`/`FCOS` stay the x87 transcendental opaque unless
/// [`OpaqueExpansion::math`](architectura_core::OpaqueExpansion::math) is set.
/// That math option also selects the Bochs approximation for FP16 reciprocals
/// and reciprocal square roots, whose native result bits are unspecified.
///
/// A row whose lift selects among several routes by decoded form (the MMX
/// profile, the architectural-segmentation routes, the x87/SSE state images)
/// resolves here to its canonical route; [`crate::x86::lift`] refines it per form.
pub fn program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    program_for_with_expansion(mnemonic, architectura_core::OpaqueExpansion::NONE)
}

fn suffixed_program(
    mnemonic: &str,
    suffix: &[u8],
    lookup: impl FnOnce(&str) -> Option<&'static SemProgram>,
) -> Option<&'static SemProgram> {
    let mut route = [0u8; 32];
    let buffer = route.get_mut(..mnemonic.len().checked_add(suffix.len())?)?;
    buffer[..mnemonic.len()].copy_from_slice(mnemonic.as_bytes());
    buffer[mnemonic.len()..].copy_from_slice(suffix);
    lookup(core::str::from_utf8(buffer).ok()?)
}

/// EVEX variants of mnemonics shared with VEX.
pub(crate) fn evex_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    suffixed_program(mnemonic, b".evex", |route| {
        generated_avx_packed_fp_programs::program_for(route)
            .or_else(|| generated_avx_packed_fp_unary_programs::program_for(route))
            .or_else(|| generated_comis_programs::program_for(route))
            .or_else(|| generated_avx_masked_moves_programs::program_for(route))
            .or_else(|| generated_non_temporal_programs::program_for(route))
            .or_else(|| generated_lane_extract_insert_programs::program_for(route))
            .or_else(|| generated_extractps_programs::program_for(route))
            .or_else(|| generated_lane_gpr_insert_programs::program_for(route))
            .or_else(|| generated_scalar_half_moves_programs::program_for(route))
            .or_else(|| generated_packed_conversions_programs::program_for(route))
            .or_else(|| generated_wide_fp_conversions_programs::program_for(route))
            .or_else(|| generated_vector_broadcast_programs::program_for(route))
            .or_else(|| generated_vbroadcastss_programs::program_for(route))
            .or_else(|| generated_avx_legacy_permute_programs::program_for(route))
            .or_else(|| generated_shuf_fp_programs::program_for(route))
            .or_else(|| generated_unpack_fp_programs::program_for(route))
            .or_else(|| generated_punpck_programs::program_for(route))
            .or_else(|| generated_fp_lane_special_programs::program_for(route))
            .or_else(|| generated_avx_logic_programs::program_for(route))
            .or_else(|| generated_avx_shuffles_programs::program_for(route))
            .or_else(|| generated_palignr_programs::program_for(route))
            .or_else(|| generated_avx_extend_programs::program_for(route))
            .or_else(|| generated_pack_sse_programs::program_for(route))
            .or_else(|| generated_avx_int_basic_programs::program_for(route))
            .or_else(|| generated_avx_int_sat_programs::program_for(route))
            .or_else(|| generated_avx_int_minmax_compare_programs::program_for(route))
            .or_else(|| generated_avx_mul_programs::program_for(route))
            .or_else(|| generated_avx_mul_extensions_programs::program_for(route))
            .or_else(|| generated_avx_vnni_programs::program_for(route))
            .or_else(|| generated_avx_ifma_programs::program_for(route))
            .or_else(|| generated_ssse3_packed_arith_special_programs::program_for(route))
            .or_else(|| generated_avx_fixed_shifts_programs::program_for(route))
            .or_else(|| generated_avx_variable_shift_abs_programs::program_for(route))
            .or_else(|| generated_vex_scalar_fp_programs::program_for(route))
            .or_else(|| generated_avx_fma_programs::program_for(route))
    })
}

/// The program of a decoded instruction with an MMX register operand (the
/// decoded-form selection of the legacy MMX profile, `semantics/x86/mmx.asem`):
/// the `<MNEMONIC>.mmx` route of a row shared with a 128-bit XMM program, else
/// the row's own route when every encoding of the row is an MMX one. `None`
/// refuses the form: an MMX operand never reaches an XMM program.
pub fn mmx_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    suffixed_program(mnemonic, b".mmx", generated_mmx_programs::program_for)
        .or_else(|| generated_mmx_programs::program_for(mnemonic))
}

/// Resolve a mnemonic under an explicit opaque-expansion policy.
pub fn program_for_with_expansion(
    mnemonic: &str,
    expansion: architectura_core::OpaqueExpansion,
) -> Option<&'static SemProgram> {
    // The exact x87 routes (`x87_exact.asem`) own every x87 data, compare
    // and control row.
    if let Some(program) = generated_x87_exact_programs::program_for(mnemonic) {
        return Some(program);
    }
    // The x87/SSE state-image rows (`x87_state_image.asem`) resolve to their
    // canonical route; the lift refines it per decoded form, mode and
    // segmentation model (`x87_projection::state_image_route`), as the MMX and
    // architectural-segmentation routes refine theirs.
    if let Some(route) = crate::x86::x87_projection::canonical_state_image_route(mnemonic) {
        return crate::x86::x87_projection::state_image_program(route);
    }
    if mnemonic.starts_with("KNC_") {
        return knc_program_for(mnemonic);
    }
    if let Some(program) = generated_push_pop_all_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_xlat_programs::program_for(mnemonic) {
        return Some(program);
    }
    if expansion.math {
        let fp16_route = match mnemonic {
            "VRCPPH" => Some("VRCPPH.bochs"),
            "VRCPSH" => Some("VRCPSH.bochs"),
            "VRSQRTPH" => Some("VRSQRTPH.bochs"),
            "VRSQRTSH" => Some("VRSQRTSH.bochs"),
            _ => None,
        };
        if let Some(route) = fp16_route
            && let Some(program) = generated_fp16_programs::program_for(route)
        {
            return Some(program);
        }
        let ir_route = match mnemonic {
            "FSIN" => Some("FSIN.ir"),
            "FCOS" => Some("FCOS.ir"),
            "F2XM1" => Some("F2XM1.ir"),
            "FSINCOS" => Some("FSINCOS.ir"),
            "FPTAN" => Some("FPTAN.ir"),
            _ => None,
        };
        if let Some(route) = ir_route
            && let Some(program) = generated_x87_control_remaining_programs::program_for(route)
        {
            return Some(program);
        }
    }
    if let Some(program) = generated_fp16_programs::program_for(mnemonic) {
        return Some(program);
    }
    if expansion.crypto {
        let ir_route = match mnemonic {
            "VSHA512RNDS2" => Some("VSHA512RNDS2.ir"),
            "VSHA512MSG1" => Some("VSHA512MSG1.ir"),
            "VSHA512MSG2" => Some("VSHA512MSG2.ir"),
            "VSM3MSG1" => Some("VSM3MSG1.ir"),
            "VSM3MSG2" => Some("VSM3MSG2.ir"),
            "VCVTNEPS2BF16" => Some("VCVTNEPS2BF16.ir"),
            "VCVTNEPS2BF16.evex" => Some("VCVTNEPS2BF16.evex.ir"),
            "VCVTNEOPH2PS" => Some("VCVTNEOPH2PS.ir"),
            "VCVTNEEPH2PS" => Some("VCVTNEEPH2PS.ir"),
            "VCVTNEEBF162PS" => Some("VCVTNEEBF162PS.ir"),
            "VCVTNEOBF162PS" => Some("VCVTNEOBF162PS.ir"),
            "VBCSTNESH2PS" => Some("VBCSTNESH2PS.ir"),
            "VBCSTNEBF162PS" => Some("VBCSTNEBF162PS.ir"),
            _ => None,
        };
        if let Some(route) = ir_route
            && let Some(program) = generated_avx_vex_extensions_programs::program_for(route)
        {
            return Some(program);
        }
    }
    if let Some(program) = vendor_program_for(mnemonic, expansion) {
        return Some(program);
    }
    if !expansion.crypto
        && let Some(program) = generated_crypto_compact_programs::program_for(mnemonic)
    {
        return Some(program);
    }
    if let Some(program) = generated_system_transitions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_system_state_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_msr_list_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_msr_imm_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_cet_shadow_stack_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_cet_ibt_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_control_traps_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_system_memory_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_shifts_bitops_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_control_flow_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_control_flow_traps_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_integer_arithmetic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_gpr_core_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_alu_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_alu_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_shifts_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_mul_div_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_imul_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_movrs_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_conditional_compare_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_apx_conditional_move_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_gpr_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_stack_push_pop_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_nop_family_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_non_temporal_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_segmentation_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_far_control_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_near_branch_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bcd_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bound_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_mpx_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_keylocker_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_opmask_transfer_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_atomic_rmw_mem_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_sse4a_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_cmpccxadd_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_conditional_move_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_virtualization_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_crypto_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_privileged_misc_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_amx_tile_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx512_fp_special_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vector_memory_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_system_misc_remaining_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_port_io_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_monitor_wait_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_tsx_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_cet_supervisor_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_user_interrupts_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_secure_enclaves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_sys_misc_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_x87_control_remaining_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_fp_compare_family_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_fp_lane_special_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_lane_gpr_insert_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_fma_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_rotate_funnel_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_align_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_narrow_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_packed_unop_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_masked_memory_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_andn_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bit_count_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bit_scan_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bit_extract_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_mulx_adx_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_int_basic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_int_minmax_compare_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_int_sat_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vector_broadcast_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_flags_stack_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_comis_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_xop_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vbroadcastss_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_control_misc_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_tbm_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bls_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_xadd_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_compare_exchange_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vzero_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_leave_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_mxcsr_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_timestamp_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_fences_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_hardware_rng_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_flag_control_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_flag_transfer_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_sign_extend_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_int_basic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_mul_low_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_mulhi_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_int_sat_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_logic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_fp_binary_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_conversions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_conversions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_fp_binary_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_fp_sqrt_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_shift_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_logic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_mul_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_mul_extensions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_ternary_logic_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_shuffles_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vex_scalar_fp_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx512_conflict_broadcast_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx512_knights_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_special_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_ssse3_packed_arith_special_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx512_blend_broadcast_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_scalar_half_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_128_insert_extract_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_variable_shift_abs_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_wide_fp_conversions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_polynomial_crypto_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_masked_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_compress_expand_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_fixed_shifts_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_unsigned_dword_fp_conversions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_gfni_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_pcmpstr_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_string_ops_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_compare_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_ptest_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_lane_extract_insert_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_extend_sse_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_extend_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_packed_fp_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_packed_fp_unary_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_punpck_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_unpack_fp_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_blend_sse_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_palignr_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_shuf_fp_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_extractps_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_plain_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_movbe_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_mmx_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_pshuf_sse_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_vextract_insert_blocks_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_psign_sse_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_pack_sse_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_packed_avg_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_psadbw_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_opmask_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_opmask_q_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_opmask_test_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_opmask_moves_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_mask_compare_test_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_vnni_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_vex_extensions_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_ifma_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_permute_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_bit_permute_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_avx_legacy_permute_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_bmi2_shift_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_kshift_programs::program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_kunpck_programs::program_for(mnemonic) {
        return Some(program);
    }
    generated_execution_hints_programs::program_for(mnemonic)
}

// CWD/CDQ/CQO/CBW/CWDE/CDQE are generated from `semantics/x86/sign_extend.asem`.

// XADD is generated from `semantics/x86/xadd.asem`.

// CMPXCHG, CMPXCHG8B and CMPXCHG16B are generated from
// `semantics/x86/compare_exchange.asem`; their LOCK realizations from
// `semantics/x86/atomic_compare_exchange{,_wide}.asem`.

// ─────────────────────── x86 locked memory forms ───────────────────────

// Every LOCK realization is generated from a `semantics/x86/atomic_*.asem` unit.

/// Atomic program for one admitted x86 memory form. The caller owns the
/// decoded-form checks (explicit LOCK and memory destination).
pub fn atomic_program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    if let Some(program) = generated_atomic_xchg_programs::atomic_program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_atomic_alu_programs::atomic_program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_atomic_carry_programs::atomic_program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_atomic_bitops_programs::atomic_program_for(mnemonic) {
        return Some(program);
    }
    if let Some(program) = generated_atomic_compare_exchange_programs::atomic_program_for(mnemonic)
    {
        return Some(program);
    }
    generated_atomic_compare_exchange_wide_programs::atomic_program_for(mnemonic)
}

#[cfg(test)]
mod vm_tests {
    use super::*;
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use crate::x86::{profile_of, regmap, LONG64, X86_MANIFEST};
    use architectura_core::vm::CompareExchangeFailureOrderingSource;
    use architectura_core::vm::ControlCaseSpecRef;
    use architectura_core::{
        dispatch, BinOp, BinaryMode, CompareExchangeFailureOrdering, ControlDestination,
        ControlGuard, ControlSchedule, ControlTarget, ControlTransferKind, DelaySlotDisposition,
        FlowClass, InsnView, LiftCtx, NoState, OpKind, OperandView, Pattern, RegisterDesc,
        RegisterId, ReservationId, SemEntry, SemanticControl,
    };
    // The routes these tests exercise are the generated programs dispatch uses.
    use super::generated_amx_tile_programs::{TDPBSSD, TILELOADD, TILERELEASE, TILEZERO};
    use super::generated_avx512_fp_special_programs::{
        RCPPS, RCPSS, VFIXUPIMMPS, VFIXUPIMMSD, VFPCLASSPS, VFPCLASSSS, VGETEXPPS, VGETEXPSS,
        VGETMANTSS, VRANGEPS, VRANGESD, VRCPSS, VRNDSCALEPS, VRNDSCALESS, VSCALEFPS, VSCALEFSD,
    };
    use super::generated_avx_legacy_permute_programs::{VPERM2I128, VPERMILPD, VPERMILPS};
    use super::generated_control_flow_traps_programs::{INT, INT3};
    use super::generated_control_traps_programs::UD2;
    use super::generated_crypto_programs::{CRC32, SHA1RNDS4, SHA256RNDS2};
    use super::generated_integer_arithmetic_programs::{DIV, IDIV, IMUL, MUL};
    use super::generated_opmask_programs::KANDNW;
    use super::generated_system_misc_remaining_programs::{CPUID, PDEP, PEXT};
    use super::generated_vector_memory_programs::{
        VPGATHERDD, VPGATHERQD, VPSCATTERDD, VPSCATTERQD,
    };

    /// The general software-interrupt trap (`INT imm8`).
    const SOFTWARE_INTERRUPT: FaultKind =
        FaultKind::new("INT", FaultTrigger::Software, FaultClass::Trap);
    /// `INTO`'s overflow trap.
    const OF: FaultKind = FaultKind::new("#OF", FaultTrigger::Overflow, FaultClass::Trap);

    #[test]
    fn ordinary_and_atomic_routes_can_share_one_mnemonic() {
        let ordinary = program_for("XADD").expect("ordinary XADD route");
        let atomic = atomic_program_for("XADD").expect("atomic XADD route");
        assert!(!std::ptr::eq(ordinary, atomic));

        // RAO-INT is the counter-example to XADD above: it is unconditionally
        // atomic rather than LOCK-gated, so it belongs in the *ordinary*
        // dispatcher with its AtomicRmw event in the body. Registering it as an
        // `atomic route` put it behind `atomic_program_for`, which
        // `lift_with_limits` only consults for an explicit LOCK prefix (or
        // memory XCHG) — so the programs existed and lift never reached them.
        assert!(generated_atomic_rmw_mem_programs::program_for("AADD").is_some());
        assert!(program_for("AADD").is_some());
        assert!(atomic_program_for("AADD").is_none());
    }

    #[test]
    fn xchg_atomic_route_does_not_change_ordinary_lookup() {
        let generated = generated_atomic_xchg_programs::atomic_program_for("XCHG")
            .expect("generated XCHG atomic route");
        let atomic = atomic_program_for("XCHG").expect("XCHG atomic route");
        // A memory destination makes XCHG implicitly locked, so `lift` reaches
        // the atomic route before `program_for` is consulted at all. The
        // register-to-register encodings are an ordinary swap, and since the
        // scalar-GPR migration they resolve through `scalar_gpr_moves.asem`
        // rather than the shared `Pattern::Xchg` template. The two must stay
        // separate programs reached through separate dispatchers.
        let ordinary = program_for("XCHG").expect("XCHG register-to-register route");

        assert!(!std::ptr::eq(ordinary, atomic));
        assert!(generated_atomic_xchg_programs::program_for("XCHG").is_none());
        assert!(std::ptr::eq(generated, atomic));
    }

    #[test]
    fn generated_atomic_and_system_routes_are_reachable() {
        for mnemonic in [
            "ADD",
            "SUB",
            "ADC",
            "SBB",
            "AND",
            "OR",
            "XOR",
            "NOT",
            "NEG",
            "INC",
            "DEC",
            "CMPXCHG",
            "XADD",
            "CMPXCHG8B",
            "CMPXCHG16B",
            "BTS",
            "BTR",
            "BTC",
        ] {
            assert!(
                atomic_program_for(mnemonic).is_some(),
                "missing atomic route for {mnemonic}"
            );
        }
        for mnemonic in [
            "SYSCALL",
            "SYSRET",
            "SYSENTER",
            "SYSEXIT",
            "IRET",
            "IRETD",
            "IRETQ",
            "INVLPG",
            "INVPCID",
            "LGDT",
            "LIDT",
            "SGDT",
            "SIDT",
            "RDMSR",
            "WRMSR",
            "XGETBV",
            "XSETBV",
            "UD0",
            "UD1",
            "UD2",
            "CLFLUSH",
            "CLFLUSHOPT",
            "CLWB",
            "XSAVE",
            "XSAVE64",
            "XSAVEC",
            "XSAVEC64",
            "XSAVEOPT",
            "XSAVEOPT64",
            "XSAVES",
            "XSAVES64",
            "XRSTOR",
            "XRSTOR64",
            "XRSTORS",
            "XRSTORS64",
        ] {
            assert!(
                program_for(mnemonic).is_some(),
                "missing generated system route for {mnemonic}"
            );
        }
        for mnemonic in [
            "BT", "SHL", "SAL", "SHR", "SAR", "SHLD", "SHRD", "ROL", "ROR", "RCL", "RCR", "CALL",
            "RET", "LOOP", "LOOPE", "LOOPNE", "INT", "INT3", "INTO", "MUL", "IMUL", "DIV", "IDIV",
            "VMXON", "VMCLEAR", "VMPTRLD", "VMXOFF", "VMLAUNCH", "VMRESUME", "VMPTRST", "VMREAD",
            "VMWRITE", "INVEPT", "INVVPID", "VMCALL", "VMFUNC", "VMRUN", "VMMCALL", "VMLOAD",
            "VMSAVE", "CLGI", "STGI", "SKINIT", "INVLPGA", "VMGEXIT",
        ] {
            assert!(
                program_for(mnemonic).is_some(),
                "missing generated remaining-family route for {mnemonic}"
            );
        }
        for mnemonic in [
            "AESDEC",
            "AESDECLAST",
            "AESENC",
            "AESENCLAST",
            "AESIMC",
            "AESKEYGENASSIST",
            "VAESDEC",
            "VAESDECLAST",
            "VAESENC",
            "VAESENCLAST",
            "VAESIMC",
            "VAESKEYGENASSIST",
            "CRC32",
            "SHA1NEXTE",
            "SHA1MSG1",
            "SHA1MSG2",
            "SHA1RNDS4",
            "SHA256MSG1",
            "SHA256MSG2",
            "SHA256RNDS2",
            "INVD",
            "WBINVD",
            "WBNOINVD",
            "PREFETCH",
            "PREFETCHW",
            "PREFETCHIT0",
            "PREFETCHIT1",
            "PREFETCHT0",
            "PREFETCHT1",
            "PREFETCHT2",
            "PREFETCHNTA",
            "LLDT",
            "LTR",
            "SLDT",
            "STR",
            "LMSW",
            "SMSW",
            "RDFSBASE",
            "RDGSBASE",
            "LKGS",
            "RDPKRU",
            "WRPKRU",
            "WRMSRNS",
            "INVLPGB",
            "TLBSYNC",
            "STTILECFG",
            "TDPBSSD",
            "TDPBSUD",
            "TDPBUSD",
            "TDPBUUD",
            "TDPBF16PS",
            "TDPFP16PS",
            "TILELOADD",
            "TILELOADDT1",
            "TILESTORED",
            "TILEZERO",
            "LDTILECFG",
            "TILERELEASE",
            "CPUID",
            "RDPMC",
            "PDEP",
            "PEXT",
            "VCOMPRESSPD",
            "VCOMPRESSPS",
            "VEXPANDPD",
            "VEXPANDPS",
            "VGATHERDPS",
            "VGATHERDPD",
            "VGATHERQPD",
            "VGATHERQPS",
            "VPGATHERDD",
            "VPGATHERDQ",
            "VPGATHERQD",
            "VPGATHERQQ",
            "VPSCATTERDD",
            "VPSCATTERDQ",
            "VPSCATTERQD",
            "VPSCATTERQQ",
        ] {
            assert!(
                program_for(mnemonic).is_some(),
                "missing generated extended-family route for {mnemonic}"
            );
        }
    }

    fn intrinsic_named(action: &SemanticAction, name: &str) -> bool {
        action.intrinsic_name() == Some(name)
    }

    /// The untagged intrinsic name for an FP binary op — what
    /// `fp_round_name` produces under `RoundMode::Dynamic`, which is what a
    /// `round(control_reg MXCSR)` operation resolves to.
    fn fp_untagged_intrinsic_name(op: FpOp) -> &'static str {
        match op {
            FpOp::Add => "fp.add",
            FpOp::Sub => "fp.sub",
            FpOp::Mul => "fp.mul",
            FpOp::Div => "fp.div",
            FpOp::Min => "fp.min",
            FpOp::Max => "fp.max",
            // The remaining ops (`Fma`, `MulX`, `MinNm`, `MaxNm`) have no x86
            // user in this test; naming them here would be untested claims
            // about the intrinsic vocabulary.
            other => panic!("no untagged intrinsic name recorded for {other:?}"),
        }
    }

    fn intrinsic_name_starts_with(action: &SemanticAction, prefix: &str) -> bool {
        action
            .intrinsic_name()
            .is_some_and(|name| name.starts_with(prefix))
    }

    fn x87_boundary_named(action: &SemanticAction, name: &str) -> bool {
        action
            .intrinsic_name()
            .is_some_and(|actual| actual == name || actual.strip_prefix("x86.") == Some(name))
    }

    fn x87_boundary_named_in(recorder: &ActionRecorder, name: &str) -> bool {
        recorder
            .actions
            .iter()
            .any(|action| x87_boundary_named(action, name))
    }

    fn first_authored_opaque(program: &'static SemProgram) -> architectura_core::OpaqueIntrinsic {
        fn find(
            ops: &[architectura_core::vm::MicroOpRef<'_>],
        ) -> Option<architectura_core::OpaqueIntrinsic> {
            ops.iter().find_map(|operation| match operation {
                architectura_core::vm::MicroOpRef::OpaqueIntrinsic {
                    dsts,
                    args,
                    descriptor,
                    ..
                } => Some(
                    descriptor
                        .materialize_with_limits(
                            &vec![1; args.len()],
                            &vec![1; dsts.len()],
                            &architectura_core::ResourceLimits::STANDARD,
                        )
                        .expect("authored opaque descriptor"),
                ),
                architectura_core::vm::MicroOpRef::StaticIf { then, els, .. } => {
                    find(then).or_else(|| find(els))
                }
                architectura_core::vm::MicroOpRef::Unroll { body, .. } => find(body),
                _ => None,
            })
        }
        find(program.ops).expect("program contains an authored opaque operation")
    }

    struct MockInsn {
        ops: Vec<OperandView>,
        width: u16,
    }
    impl InsnView for MockInsn {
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
            3
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1003
        }
    }
    fn reg(cid: u32, bits: u16) -> OperandView {
        OperandView::Register(RegisterDesc::physical(cid, regmap::ARCH, bits))
    }
    /// A string instruction's implicit `[rSI]`/`[rDI]` memory operand.
    fn string_mem(cid: u32, bits: u16) -> OperandView {
        OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(cid, regmap::ARCH, 64),
            bits,
        ))
    }
    /// The decoded string operands in iced's order: `CMPS` names `[rSI]`
    /// first, `MOVS`/`LODS`/`STOS`/`SCAS` the destination side first.
    fn string_ops(mnemonic: &str, bits: u16) -> Vec<OperandView> {
        if mnemonic == "CMPS" {
            vec![string_mem(regmap::RSI, bits), string_mem(regmap::RDI, bits)]
        } else {
            vec![string_mem(regmap::RDI, bits), string_mem(regmap::RSI, bits)]
        }
    }

    fn immediate(value: u64, bits: u16) -> OperandView {
        OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(value, bits)
                .expect("test immediate fits its declared width"),
        )
    }

    fn record(insn: &MockInsn, entry: &SemEntry) -> (SemanticControl<ValueRef>, ActionRecorder) {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            let entry = match entry.program {
                Some(_) => *entry,
                None => entry.program(program_for(entry.mnemonic).expect("row has a program")),
            };
            dispatch(&mut ctx, insn, &entry).expect("valid test semantics")
        };
        (effect, rec)
    }

    /// Exercise a retained compositional program directly without admitting it
    /// through the public x86 lift API. These structural tests keep unfinished
    /// work inspectable while `crate::x86::lift` rejects its partial fidelity before
    /// emitter mutation.
    fn record_non_admitted_program(insn: &MockInsn, mnemonic: &'static str) -> ActionRecorder {
        let program = program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic}: no authored program to exercise"));
        record(
            insn,
            &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program),
        )
        .1
    }

    /// A mock carrying an AVX-512 write-mask (and optional `{1toN}` broadcast).
    struct MaskMock {
        ops: Vec<OperandView>,
        width: u16,
        mask: Option<architectura_core::WriteMask>,
        broadcast: bool,
    }
    impl InsnView for MaskMock {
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
            6
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1006
        }
        fn write_mask(&self) -> Option<architectura_core::WriteMask> {
            self.mask
        }
        fn is_broadcast(&self) -> bool {
            self.broadcast
        }
    }
    fn record_mask(insn: &MaskMock, prog: &'static SemProgram) -> ActionRecorder {
        let entry =
            SemEntry::sem("VPADDD", Pattern::Nop, OpKind::None, Default::default()).program(prog);
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1006,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, insn, &entry).expect("valid test semantics");
        }
        rec
    }

    /// A minimal insn that reports an EVEX embedded static-rounding decorator.
    struct RoundMock {
        ops: Vec<OperandView>,
        width: u16,
        er: Option<architectura_core::RoundMode>,
        sae: bool,
    }
    impl InsnView for RoundMock {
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
            6
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1006
        }
        fn embedded_rounding(&self) -> Option<architectura_core::RoundMode> {
            self.er
        }
        fn suppresses_all_exceptions(&self) -> bool {
            self.sae
        }
    }

    /// AVX-512 embedded rounding `{er}` overrides `MXCSR` across arithmetic and
    /// conversion families. Each lane becomes a rounding-tagged op under
    /// `{ru-sae}` and a plain (dynamic-rounding) op without it.
    #[test]
    fn avx512_embedded_rounding_overrides_mxcsr() {
        use architectura_core::RoundMode;
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                512,
            ))
        };
        let run = |prog: &'static SemProgram, ops: Vec<OperandView>, er| {
            let entry = SemEntry::sem("VADDPS", Pattern::Nop, OpKind::None, Default::default())
                .program(prog);
            let mut rec = ActionRecorder::new();
            let profile = profile_of(LONG64).unwrap();
            let mut state = NoState;
            let insn = RoundMock {
                ops,
                width: 512,
                er,
                sae: false,
            };
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1006,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, &insn, &entry).expect("valid test semantics");
            rec
        };
        // Count a rounding-tagged intrinsic (recorded via intrinsic_value → `Intrinsic`),
        // a rounding-tagged `FpBinOpEx` (recorded as `IntrinsicMulti`), and plain ops.
        let named = |rec: &ActionRecorder, n: &str| {
            rec.actions.iter().filter(|a| intrinsic_named(a, n)).count()
        };

        // VADDPS: 16 dword lanes. `{ru-sae}` → 16 `fp.add.rtp`; unrounded → 16
        // status-bearing `fp.add` (IntrinsicMulti) rather than bare FpBinOp.
        let three = || vec![v(0), v(1), v(2)];
        let rec = run(&generated_avx_packed_fp_programs::VADDPS, three(), None);
        assert_eq!(named(&rec, "fp.add"), 16);
        assert_eq!(named(&rec, "fp.add.rtp"), 0);
        let rec = run(
            &generated_avx_packed_fp_programs::VADDPS,
            three(),
            Some(RoundMode::Up),
        );
        assert_eq!(
            named(&rec, "fp.add.rtp"),
            16,
            "VADDPS{{ru-sae}} rounds every lane"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::FpBinOp { .. }))
                .count(),
            0
        );

        // VFMADD213PS: 3 sources, 16 lanes. `{ru-sae}` → 16 `fp.fma.rtp`, no plain `fp.fma`.
        let rec = run(
            &generated_avx_fma_programs::VFMADD213PS,
            three(),
            Some(RoundMode::Up),
        );
        assert_eq!(
            named(&rec, "fp.fma.rtp"),
            16,
            "VFMADD{{ru-sae}} rounds the fused result"
        );
        assert_eq!(named(&rec, "fp.fma"), 0, "no FMA lane falls back to MXCSR");
        let rec = run(&generated_avx_fma_programs::VFMADD213PS, three(), None);
        assert_eq!(named(&rec, "fp.fma"), 16);
        assert_eq!(named(&rec, "fp.fma.rtp"), 0);

        // VSQRTPS: 2 operands (dst,src), 16 lanes. `{ru-sae}` → 16 `fp.sqrt.rtp`.
        let two = || vec![v(0), v(1)];
        let rec = run(
            &generated_avx_packed_fp_unary_programs::VSQRTPS_EVEX,
            two(),
            Some(RoundMode::Up),
        );
        assert_eq!(
            named(&rec, "fp.sqrt.rtp"),
            16,
            "VSQRTPS{{ru-sae}} rounds every lane"
        );
        assert_eq!(named(&rec, "fp.sqrt"), 0);
        let rec = run(
            &generated_avx_packed_fp_unary_programs::VSQRTPS_EVEX,
            two(),
            None,
        );
        assert_eq!(named(&rec, "fp.sqrt"), 16);
        assert_eq!(named(&rec, "fp.sqrt.rtp"), 0);

        // VCVTDQ2PS: integer→FP conversion retains the same source selection.
        let rec = run(&VCVTDQ2PS, two(), Some(RoundMode::Up));
        assert_eq!(named(&rec, "sint.to_fp.rtp"), 16);
        assert_eq!(named(&rec, "sint.to_fp"), 0);
        let rec = run(&VCVTDQ2PS, two(), None);
        assert_eq!(named(&rec, "sint.to_fp"), 16);
        assert_eq!(named(&rec, "sint.to_fp.rtp"), 0);

        let entry = SemEntry::sem("VCVTDQ2PS", Pattern::Nop, OpKind::None, Default::default())
            .program(&VCVTDQ2PS);
        let dynamic = RoundMock {
            sae: false,
            ops: two(),
            width: 512,
            er: None,
        };
        let embedded = RoundMock {
            sae: false,
            ops: two(),
            width: 512,
            er: Some(RoundMode::Up),
        };
        let reads_mxcsr = |insn: &RoundMock| {
            architectura_core::infer_program_effects_for_insn(&VCVTDQ2PS, insn, &entry)
                .unwrap()
                .register_effects
                .iter()
                .any(|effect| {
                    effect.target
                        == architectura_core::ProgramRegisterTarget::Storage(sys_id(regmap::MXCSR))
                        && effect.kind == architectura_core::ProgramRegisterEffectKind::Read
                })
        };
        assert!(reads_mxcsr(&dynamic));
        assert!(!reads_mxcsr(&embedded));
    }

    /// `{sae}` suppresses every floating-point exception, so the encoding must
    /// not write MXCSR's sticky flags.
    ///
    /// The bare decorator is the case `{er}` does not cover: iced reports it
    /// through `suppress_all_exceptions` while `rounding_control` stays `None`,
    /// so a program branching on embedded rounding alone would fold anyway and
    /// claim sticky-flag writes the instruction never performs.
    /// `BuildPred::SuppressAllExceptions` is the disjunction of the two.
    #[test]
    fn a_sae_encoding_suppresses_the_mxcsr_status_write() {
        let entry = SemEntry::sem("VCVTDQ2PS", Pattern::Nop, OpKind::None, Default::default())
            .program(&VCVTDQ2PS);
        let operands = || {
            vec![
                OperandView::Register(RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 512)),
                OperandView::Register(RegisterDesc::physical(
                    regmap::VEC_BASE + 1,
                    regmap::ARCH,
                    512,
                )),
            ]
        };
        let mxcsr_effects = |insn: &RoundMock| {
            architectura_core::infer_program_effects_for_insn(&VCVTDQ2PS, insn, &entry)
                .unwrap()
                .register_effects
                .iter()
                .filter(|effect| {
                    // The rounding dependency is a whole-register `Storage`
                    // target; the fold reads and writes a 32-bit `Slice` of the
                    // same register. Both are MXCSR.
                    match effect.target {
                        architectura_core::ProgramRegisterTarget::Storage(id) => {
                            id == sys_id(regmap::MXCSR)
                        }
                        architectura_core::ProgramRegisterTarget::Slice(desc) => {
                            desc.id == sys_id(regmap::MXCSR)
                        }
                        _ => false,
                    }
                })
                .map(|effect| effect.kind)
                .collect::<Vec<_>>()
        };
        let writes_mxcsr = |insn: &RoundMock| {
            mxcsr_effects(insn).contains(&architectura_core::ProgramRegisterEffectKind::Write)
        };

        let plain = RoundMock {
            ops: operands(),
            width: 512,
            er: None,
            sae: false,
        };
        let suppressed = RoundMock {
            ops: operands(),
            width: 512,
            er: None,
            sae: true,
        };
        let statically_rounded = RoundMock {
            ops: operands(),
            width: 512,
            er: Some(architectura_core::RoundMode::Up),
            sae: false,
        };

        assert!(
            writes_mxcsr(&plain),
            "a plain encoding accumulates its IEEE status into the sticky flags"
        );
        assert!(
            !writes_mxcsr(&suppressed),
            "`{{sae}}` raises nothing, so nothing reaches the sticky flags"
        );
        assert!(
            !writes_mxcsr(&statically_rounded),
            "`{{er}}` implies SAE, so it must be suppressed too"
        );
    }

    /// Converting a signed dword to binary64 is exact and therefore has no
    /// rounding-control dependency. A signed qword may be inexact, so its
    /// undecorated EVEX/VEX form reads MXCSR while `{er}` replaces that source.
    #[test]
    fn scalar_integer_to_double_tracks_only_real_rounding_dependencies() {
        use architectura_core::RoundMode;

        let xmm = |code| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + code,
                regmap::ARCH,
                128,
            ))
        };
        let reads_mxcsr = |source_bits, er| {
            let insn = RoundMock {
                sae: false,
                ops: vec![
                    xmm(0),
                    xmm(1),
                    OperandView::Register(RegisterDesc::physical(
                        regmap::RAX,
                        regmap::ARCH,
                        source_bits,
                    )),
                ],
                width: 128,
                er,
            };
            let entry = SemEntry::sem("VCVTSI2SD", Pattern::Nop, OpKind::None, Default::default())
                .program(&VCVTSI2SD);
            architectura_core::infer_program_effects_for_insn(&VCVTSI2SD, &insn, &entry)
                .expect("valid scalar conversion")
                .register_effects
                .iter()
                .any(|effect| {
                    effect.target
                        == architectura_core::ProgramRegisterTarget::Storage(sys_id(regmap::MXCSR))
                        && effect.kind == architectura_core::ProgramRegisterEffectKind::Read
                })
        };

        assert!(!reads_mxcsr(32, None));
        assert!(reads_mxcsr(64, None));
        assert!(!reads_mxcsr(64, Some(RoundMode::Up)));
    }

    fn declares_mxcsr_read(
        program: &'static SemProgram,
        mnemonic: &'static str,
        insn: &dyn InsnView,
    ) -> bool {
        let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
            .program(program);
        architectura_core::infer_program_effects_for_insn(program, insn, &entry)
            .expect("program effects are inferable")
            .register_effects
            .iter()
            .any(|effect| {
                use architectura_core::{ProgramRegisterEffectKind, ProgramRegisterTarget};
                effect.kind == ProgramRegisterEffectKind::Read
                    && match effect.target {
                        ProgramRegisterTarget::Storage(id) => id == sys_id(regmap::MXCSR),
                        ProgramRegisterTarget::Slice(reg) => reg.id == sys_id(regmap::MXCSR),
                        _ => false,
                    }
            })
    }

    /// Both conversions read MXCSR for DAZ and exception handling. Only
    /// CVTPS2PI uses its rounding control field.
    #[test]
    fn packed_conversions_record_their_mxcsr_rounding_dependency() {
        use super::generated_mmx_programs::{CVTPS2PI, CVTTPS2PI};
        use architectura_core::vm::{MicroOpRef, RoundSrc};
        use architectura_core::RoundMode;

        fn rounding_source(ops: &[MicroOpRef<'_>]) -> Option<RoundSrc> {
            ops.iter().find_map(|op| match op {
                MicroOpRef::FpToIntEx { round, .. } => Some(*round),
                MicroOpRef::StaticIf { then, els, .. } => {
                    rounding_source(then).or_else(|| rounding_source(els))
                }
                MicroOpRef::Unroll { body, .. } => rounding_source(body),
                _ => None,
            })
        }

        let insn = RoundMock {
            sae: false,
            ops: vec![
                OperandView::Register(RegisterDesc::physical(regmap::MMX_BASE, regmap::ARCH, 64)),
                OperandView::Register(RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128)),
            ],
            width: 128,
            er: None,
        };
        assert!(declares_mxcsr_read(&CVTPS2PI, "CVTPS2PI", &insn));
        assert!(declares_mxcsr_read(&CVTTPS2PI, "CVTTPS2PI", &insn));
        assert_eq!(
            rounding_source(CVTPS2PI.ops),
            Some(RoundSrc::ControlReg(sys_id(regmap::MXCSR)))
        );
        assert_eq!(
            rounding_source(CVTTPS2PI.ops),
            Some(RoundSrc::Static(RoundMode::Zero))
        );
    }

    /// FP arithmetic rounds by MXCSR.RC unless an EVEX `{er}` decorator replaces
    /// it, so every one of these must record the read.
    ///
    /// `addps.pdf`, EVEX Operation: "IF (VL = 512) AND (EVEX.b = 1) THEN
    /// SET_ROUNDING_MODE_FOR_THIS_INSTRUCTION(EVEX.RC); ELSE
    /// SET_ROUNDING_MODE_FOR_THIS_INSTRUCTION(MXCSR.RC); FI;" — and the `ELSE`
    /// covers every legacy and VEX encoding plus every EVEX one without `{er}`.
    /// These reached a rounding-free `VecFpBinOp`/`FpBinOp` that had nowhere to
    /// name a control register, so the effect summary asserted a complete read
    /// set that excluded MXCSR — an under-approximation in a summary documented
    /// as a conservative may-effect set.
    #[test]
    fn fp_arithmetic_records_its_mxcsr_rounding_dependency() {
        let vector = |lanes: u16| RoundMock {
            sae: false,
            ops: (0..lanes)
                .map(|index| {
                    OperandView::Register(RegisterDesc::physical(
                        regmap::VEC_BASE + u32::from(index),
                        regmap::ARCH,
                        128,
                    ))
                })
                .collect(),
            width: 128,
            er: None,
        };
        // (mnemonic, operand count) — the VEX forms are three-operand.
        for (mnemonic, operands) in [
            ("ADDPS", 2u16),
            ("SUBPS", 2),
            ("MULPS", 2),
            ("DIVPS", 2),
            ("ADDSS", 2),
            ("SQRTPS", 2),
            ("VADDPS", 3),
            ("VMULPS", 3),
            ("VDIVPS", 3),
            ("VADDSS", 3),
        ] {
            let program = program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} resolves to a generated program"));
            assert!(
                declares_mxcsr_read(program, mnemonic, &vector(operands)),
                "{mnemonic} rounds by MXCSR.RC and must record the read"
            );
        }
    }

    /// `roundps.pdf`, Operation: "IF (imm[2] = '1) THEN // rounding mode is
    /// determined by MXCSR.RC". The immediate selects the *source* of the mode,
    /// so the dependency is immediate-dependent and both arms have to be modeled.
    #[test]
    fn round_family_uses_mxcsr_rounding_only_when_imm8_bit2_selects_it() {
        use architectura_core::{ProgramRegisterEffectKind, ProgramRegisterTarget};

        let ops = |imm: u64| RoundMock {
            sae: false,
            ops: vec![
                OperandView::Register(RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128)),
                OperandView::Register(RegisterDesc::physical(
                    regmap::VEC_BASE + 1,
                    regmap::ARCH,
                    128,
                )),
                immediate(imm, 8),
            ],
            width: 128,
            er: None,
        };
        let prog = &crate::x86::programs::generated_fp_lane_special_programs::ROUNDPS;
        let entry =
            SemEntry::sem("ROUNDPS", Pattern::Nop, OpKind::None, Default::default()).program(prog);
        let reads_rounding_control = |imm| {
            let effects =
                architectura_core::infer_program_effects_for_insn(prog, &ops(imm), &entry)
                    .expect("ROUNDPS effects are inferable");
            // RoundSrc records a storage read. Explicit reads for DAZ and
            // exception handling use slices and are present in both arms.
            effects.register_effects.iter().any(|effect| {
                effect.kind == ProgramRegisterEffectKind::Read
                    && effect.target == ProgramRegisterTarget::Storage(sys_id(regmap::MXCSR))
            })
        };
        assert!(
            reads_rounding_control(0b0000_0100),
            "imm8[2]=1 takes the mode from MXCSR.RC"
        );
        assert!(
            !reads_rounding_control(0b0000_0011),
            "imm8[2]=0 takes the mode from imm8[1:0]"
        );
        assert!(
            declares_mxcsr_read(prog, "ROUNDPS", &ops(0b0000_0011)),
            "the immediate arm still reads MXCSR for DAZ and exception handling"
        );
    }

    /// The signed FMA families fuse one multiply-add per lane (like `VFMADD`) and
    /// negate the multiplicand (`VFNMADD`/`VFNMSUB`) and/or the addend
    /// (`VFMSUB`/`VFNMSUB`) inside that fused op: a NaN operand keeps its sign
    /// (host-verified, `archsem-ref/tests/x86_fma_nan_sign.rs`), so no family
    /// emits an unconditional `fp.neg`, and each signed stream differs from VFMADD.
    #[test]
    fn avx_signed_fma_families() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let run = |prog: &'static SemProgram| {
            let entry = SemEntry::sem(
                "VFMSUB213PS",
                Pattern::Nop,
                OpKind::None,
                Default::default(),
            )
            .program(prog);
            let mut rec = ActionRecorder::new();
            let profile = profile_of(LONG64).unwrap();
            let mut state = NoState;
            let insn = RoundMock {
                sae: false,
                ops: vec![v(0), v(1), v(2)],
                width: 256,
                er: None,
            };
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1006,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, &insn, &entry).expect("valid test semantics");
            rec
        };
        let fmas = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.fma"))
                .count()
        };
        let negs = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.neg"))
                .count()
        };
        // 256-bit / f32 → 8 lanes: every family fuses all 8.
        for prog in [
            &generated_avx_fma_programs::VFMADD213PS,
            &generated_avx_fma_programs::VFMSUB213PS,
            &generated_avx_fma_programs::VFNMADD213PS,
            &generated_avx_fma_programs::VFNMSUB213PS,
        ] {
            assert_eq!(fmas(&run(prog)), 8, "signed FMA fuses all 8 lanes");
        }
        // No family negates by an unconditional sign flip; the NaN-guarded flip
        // makes each signed stream differ from VFMADD's.
        let plain = run(&generated_avx_fma_programs::VFMADD213PS);
        for (prog, what) in [
            (
                &generated_avx_fma_programs::VFMSUB213PS,
                "VFMSUB negates the addend",
            ),
            (
                &generated_avx_fma_programs::VFNMADD213PS,
                "VFNMADD negates the multiplicand",
            ),
            (
                &generated_avx_fma_programs::VFNMSUB213PS,
                "VFNMSUB negates both",
            ),
        ] {
            let rec = run(prog);
            assert_eq!(negs(&rec), 0, "{what} without flipping a NaN's sign");
            assert_ne!(rec.actions, plain.actions, "{what}");
        }
        assert_eq!(negs(&plain), 0, "VFMADD does not negate");
    }

    /// Alternating FMA (`VFMADDSUB`/`VFMSUBADD`) fuse exactly one op per lane —
    /// only the operation the lane's parity selects, so the unused one cannot
    /// raise status — and are mirrors of each other, so their streams differ.
    #[test]
    fn avx_alternating_fma() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let run = |prog: &'static SemProgram| {
            let entry = SemEntry::sem(
                "VFMADDSUB213PS",
                Pattern::Nop,
                OpKind::None,
                Default::default(),
            )
            .program(prog);
            let mut rec = ActionRecorder::new();
            let profile = profile_of(LONG64).unwrap();
            let mut state = NoState;
            let insn = RoundMock {
                sae: false,
                ops: vec![v(0), v(1), v(2)],
                width: 256,
                er: None,
            };
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1006,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, &insn, &entry).expect("valid test semantics");
            rec
        };
        let fmas = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.fma"))
                .count()
        };
        let addsub = run(&generated_avx_fma_programs::VFMADDSUB213PS);
        let subadd = run(&generated_avx_fma_programs::VFMSUBADD213PS);
        assert_eq!(
            fmas(&addsub),
            8,
            "VFMADDSUB fuses one op per lane across 8 lanes"
        );
        assert_eq!(
            fmas(&subadd),
            8,
            "VFMSUBADD fuses one op per lane across 8 lanes"
        );
        assert_ne!(
            addsub.actions, subadd.actions,
            "ADDSUB and SUBADD flip opposite lanes"
        );
    }

    /// Scalar FMA (`VF*…SS/SD`) fuses only lane 0 and writes the destination once
    /// (its upper bits survive) — one `fp.fma` per instruction, not a per-lane fold.
    #[test]
    fn scalar_fma_lane0() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let run = |mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn {
                    ops: vec![v(0), v(1), v(2)],
                    width: 128,
                },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let fmas = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.fma"))
                .count()
        };
        let writes = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
                .count()
        };
        for (mn, p) in [
            ("VFMADD213SS", &generated_avx_fma_programs::VFMADD213SS),
            ("VFMSUB213SS", &generated_avx_fma_programs::VFMSUB213SS),
            ("VFNMADD213SS", &generated_avx_fma_programs::VFNMADD213SS),
            ("VFNMSUB213SS", &generated_avx_fma_programs::VFNMSUB213SS),
            ("VFMADD231SD", &generated_avx_fma_programs::VFMADD231SD),
        ] {
            let rec = run(mn, p);
            assert_eq!(fmas(&rec), 1, "{mn} fuses lane 0 only");
            assert_eq!(writes(&rec), 2, "{mn} writes the destination and MXCSR");
        }
    }

    /// VNNI dot-product accumulate: per dword lane, `VPDPWSSD` sums 2 word products
    /// and `VPDPBUSD` sums 4 byte products; the `…S` forms accumulate saturating.
    #[test]
    fn avx512_vnni_dot_product() {
        use architectura_core::BinOp;
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let run = |mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn {
                    ops: vec![v(0), v(1), v(2)],
                    width: 256,
                },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let count = |r: &ActionRecorder, op: BinOp| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: got, .. } if *got == op))
                .count()
        };
        // 256-bit → 8 dword lanes.
        assert_eq!(
            count(
                &run("VPDPWSSD", &generated_avx_vnni_programs::VPDPWSSD),
                BinOp::Mul,
            ),
            16,
            "VPDPWSSD: 2 word products × 8 lanes"
        );
        assert_eq!(
            count(
                &run("VPDPBUSD", &generated_avx_vnni_programs::VPDPBUSD),
                BinOp::Mul,
            ),
            32,
            "VPDPBUSD: 4 byte products × 8 lanes"
        );
        // The `…S` forms compute the same products, then saturate the exact wide
        // sum ONCE per dword lane (SDM: `SIGNED_DWORD_SATURATE(dest + p1 + p2 …)`),
        // so no partial accumulation is itself saturating.
        let clamps = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count()
        };
        for (mnemonic, program, products) in [
            (
                "VPDPWSSDS",
                &generated_avx_vnni_programs::VPDPWSSDS,
                16usize,
            ),
            ("VPDPBUSDS", &generated_avx_vnni_programs::VPDPBUSDS, 32),
        ] {
            let recorder = run(mnemonic, program);
            assert_eq!(
                count(&recorder, BinOp::Mul),
                products,
                "{mnemonic} product count"
            );
            assert_eq!(
                count(&recorder, BinOp::AddSatS),
                0,
                "{mnemonic} must not saturate per partial product"
            );
            // Two clamp selects (high and low bound) per each of the 8 lanes.
            assert_eq!(clamps(&recorder), 16, "{mnemonic} clamps once per lane");
        }
    }

    /// IFMA `VPMADD52LUQ`/`HUQ`: one 52×52 widening multiply per qword lane; the
    /// low- and high-half forms differ only by the 52-bit shift.
    #[test]
    fn avx512_ifma_madd52() {
        use architectura_core::BinOp;
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let run = |mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn {
                    ops: vec![v(0), v(1), v(2)],
                    width: 256,
                },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let wide = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        SemanticAction::BinOp {
                            op: BinOp::MulWideU,
                            ..
                        }
                    )
                })
                .count()
        };
        let lo = run("VPMADD52LUQ", &generated_avx_ifma_programs::VPMADD52LUQ);
        let hi = run("VPMADD52HUQ", &generated_avx_ifma_programs::VPMADD52HUQ);
        assert_eq!(
            wide(&lo),
            4,
            "VPMADD52LUQ: one 52×52 product per qword (256/64)"
        );
        assert_eq!(wide(&hi), 4, "VPMADD52HUQ: one 52×52 product per qword");
        assert_ne!(
            lo.actions, hi.actions,
            "low-52 and high-52 forms differ by the shift"
        );
    }

    /// AVX-512 compare-to-mask: `VPCMP{,U}D` selects the per-lane predicate from
    /// `imm8[2:0]` and packs into a K register; `VPTESTM/NM` test `(a&b)`; the
    /// `VPMOV*2M`/`VPMOVM2*` pair converts between a vector's sign bits and a mask.
    #[test]
    fn avx512_compare_to_mask() {
        use architectura_core::CmpOp;
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let imm = |x: u64| immediate(x, 8);
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 256 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let cmps = |r: &ActionRecorder, op: CmpOp| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Compare { op: got, .. } if *got == op))
                .count()
        };
        let wrote_k = |r: &ActionRecorder| {
            r.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
        };
        // VPCMPD k1, zmm2, zmm3, imm8 — 256-bit → 8 dword lanes.
        let rec = run(
            vec![k(1), v(2), v(3), imm(0)],
            "VPCMPD",
            &generated_avx_mask_compare_test_programs::VPCMPD,
        );
        assert_eq!(cmps(&rec, CmpOp::Eq), 8, "imm=0 → per-lane EQ");
        assert!(wrote_k(&rec), "VPCMPD writes the mask register");
        assert_eq!(
            cmps(
                &run(
                    vec![k(1), v(2), v(3), imm(6)],
                    "VPCMPD",
                    &generated_avx_mask_compare_test_programs::VPCMPD,
                ),
                CmpOp::SGt
            ),
            8,
            "imm=6 → signed GT"
        );
        assert_eq!(
            cmps(
                &run(
                    vec![k(1), v(2), v(3), imm(6)],
                    "VPCMPUD",
                    &generated_avx_mask_compare_test_programs::VPCMPUD,
                ),
                CmpOp::UGt
            ),
            8,
            "VPCMPUD imm=6 → unsigned GT"
        );
        assert_eq!(
            cmps(
                &run(
                    vec![k(1), v(2), v(3), imm(3)],
                    "VPCMPD",
                    &generated_avx_mask_compare_test_programs::VPCMPD,
                ),
                CmpOp::Eq
            ),
            0,
            "imm=3 (FALSE) → no compare"
        );
        // VPTESTMD/NMD test (a & b).
        assert_eq!(
            run(
                vec![k(1), v(2), v(3)],
                "VPTESTMD",
                &generated_avx_mask_compare_test_programs::VPTESTMD,
            )
            .actions
            .iter()
            .filter(|action| matches!(
                action,
                SemanticAction::Compare {
                    op: CmpOp::Ne,
                    b: ValueRef::Imm { value: 0, bits: 32 },
                    ..
                }
            ))
            .count(),
            8,
            "VPTESTMD: (a&b)!=0"
        );
        assert_eq!(
            cmps(
                &run(
                    vec![k(1), v(2), v(3)],
                    "VPTESTNMD",
                    &generated_avx_mask_compare_test_programs::VPTESTNMD,
                ),
                CmpOp::Eq
            ),
            8,
            "VPTESTNMD: (a&b)==0"
        );
        // Mask↔vector converts.
        assert!(
            wrote_k(&run(
                vec![k(1), v(2)],
                "VPMOVD2M",
                &generated_opmask_moves_programs::VPMOVD2M,
            )),
            "VPMOVD2M writes the mask"
        );
        let rec = run(
            vec![v(0), k(1)],
            "VPMOVM2D",
            &generated_opmask_moves_programs::VPMOVM2D,
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count(),
            8,
            "VPMOVM2D broadcasts the mask into 8 lanes"
        );
    }

    /// Narrow opmask logic (`KNOT`/`KXNOR`/`KADD` `{B,W,D}`) operates at the mnemonic
    /// element width (8/16/32) and zero-extends into the 64-bit K register, so bits
    /// `[63:width]` are cleared and the `KADD` carry out of the top element bit is
    /// dropped — unlike the 64-bit generic table path that leaves those bits set.
    #[test]
    fn opmask_narrow_width() {
        use architectura_core::UnOp;
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 64 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let bin_bits = |r: &ActionRecorder, want: BinOp| {
            r.actions.iter().find_map(|a| match a {
                SemanticAction::BinOp { op, bits, .. } if *op == want => Some(*bits),
                _ => None,
            })
        };
        // KADDB k1,k2,k3 with k2=0xFF,k3=0x01 → 8-bit add drops the carry: k1 = 0x00.
        let rec = run(vec![k(1), k(2), k(3)], "KADDB", &KADDB);
        assert_eq!(
            eval_stream(
                &rec,
                &[(regmap::K_BASE + 2, 0xFF), (regmap::K_BASE + 3, 0x01)],
                regmap::K_BASE + 1
            ),
            0x00,
            "KADDB drops the carry out of bit 7 (0xFF + 0x01 = 0x00, not 0x100)"
        );
        assert_eq!(bin_bits(&rec, BinOp::Add), Some(8), "KADDB adds at 8 bits");
        assert_eq!(
            bin_bits(&run(vec![k(1), k(2), k(3)], "KADDW", &KADDW), BinOp::Add),
            Some(16),
            "KADDW adds at 16 bits"
        );
        assert_eq!(
            bin_bits(&run(vec![k(1), k(2), k(3)], "KADDD", &KADDD), BinOp::Add),
            Some(32),
            "KADDD adds at 32 bits"
        );
        // KXNORB XNORs at 8 bits, so bits [63:8] are cleared on write.
        assert_eq!(
            bin_bits(&run(vec![k(1), k(2), k(3)], "KXNORB", &KXNORB), BinOp::Xnor),
            Some(8),
            "KXNORB XNORs at 8 bits"
        );
        assert_eq!(
            bin_bits(&run(vec![k(1), k(2), k(3)], "KXNORW", &KXNORW), BinOp::Xnor),
            Some(16),
            "KXNORW XNORs at 16 bits"
        );
        assert_eq!(
            bin_bits(&run(vec![k(1), k(2), k(3)], "KXNORD", &KXNORD), BinOp::Xnor),
            Some(32),
            "KXNORD XNORs at 32 bits"
        );
        // KNOTB NOTs at 8 bits and writes the K destination.
        let recn = run(vec![k(1), k(2)], "KNOTB", &KNOTB);
        assert!(
            recn.actions.iter().any(|action| matches!(
                action,
                SemanticAction::UnOp {
                    op: UnOp::Not,
                    bits: 8,
                    ..
                }
            )),
            "KNOTB NOTs at 8 bits (bits [63:8] cleared on write)"
        );
        assert!(
            recn.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1)),
            "KNOTB writes the K destination"
        );
    }

    /// AVX-512 compare/test-to-mask ops honor the destination `{k}` writemask: the
    /// packed result is ANDed with the opmask register before writeback, zeroing
    /// masked-off destination bits. Absent a `{k}`, the mask reads as all-ones.
    #[test]
    fn avx512_compare_writemask() {
        use architectura_core::WriteMask;
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let imm = |x: u64| immediate(x, 8);
        let k2 = RegisterId::physical(regmap::K_BASE + 2, regmap::ARCH);
        let ands_mask_reg = |r: &ActionRecorder| {
            r.actions.iter().any(|a| matches!(a,
                SemanticAction::BinOp { op: BinOp::And, b: ValueRef::Reg(reg), bits: 64, .. } if reg.id.cid == regmap::K_BASE + 2))
        };
        // VPCMPD k1{k2}, zmm2, zmm3, imm=0 — the compare mask is ANDed with k2.
        let rec = record_mask(
            &MaskMock {
                ops: vec![k(1), v(2), v(3), imm(0)],
                width: 256,
                mask: Some(WriteMask {
                    reg: k2,
                    zeroing: false,
                }),
                broadcast: false,
            },
            &generated_avx_mask_compare_test_programs::VPCMPD,
        );
        assert!(
            ands_mask_reg(&rec),
            "VPCMPD ANDs the compare mask with the {{k2}} writemask register"
        );
        // VPTESTMD k1{k2}, zmm2, zmm3 — likewise.
        let rec = record_mask(
            &MaskMock {
                ops: vec![k(1), v(2), v(3)],
                width: 256,
                mask: Some(WriteMask {
                    reg: k2,
                    zeroing: false,
                }),
                broadcast: false,
            },
            &generated_avx_mask_compare_test_programs::VPTESTMD,
        );
        assert!(
            ands_mask_reg(&rec),
            "VPTESTMD ANDs the test mask with the {{k2}} writemask register"
        );
        // Unmasked: the writemask reads as an all-ones immediate (no lanes cleared).
        let rec = record_mask(
            &MaskMock {
                ops: vec![k(1), v(2), v(3), imm(0)],
                width: 256,
                mask: None,
                broadcast: false,
            },
            &generated_avx_mask_compare_test_programs::VPCMPD,
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a,
                SemanticAction::BinOp { op: BinOp::And, b: ValueRef::Imm { value, bits: 64 }, .. } if *value == u64::MAX)),
            "unmasked VPCMPD ANDs against an all-ones immediate"
        );
    }

    /// AVX-512 vector rotates, down-converts, and `VALIGN`: per-lane `Rol`/`Ror`
    /// (imm broadcast or variable), narrowing (truncate / saturating clamp) into a
    /// smaller destination, and the concat-shift.
    #[test]
    fn avx512_rotate_narrow_align() {
        use architectura_core::BinOp;
        let v = |c: u32, w: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                w,
            ))
        };
        let imm = |x: u64| immediate(x, 8);
        let run = |ops: Vec<OperandView>, w: u16, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: w },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let bops = |r: &ActionRecorder, op: BinOp| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: got, .. } if *got == op))
                .count()
        };
        let inserts = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        // Rotates: VPROLD imm (8 dword rotate-lefts), VPRORVD variable (8 rotate-rights).
        assert_eq!(
            bops(
                &run(
                    vec![v(0, 256), v(1, 256), imm(5)],
                    256,
                    "VPROLD",
                    &generated_avx_rotate_funnel_programs::VPROLD,
                ),
                BinOp::Rol
            ),
            8
        );
        assert_eq!(
            bops(
                &run(
                    vec![v(0, 256), v(1, 256), v(2, 256)],
                    256,
                    "VPRORVD",
                    &generated_avx_rotate_funnel_programs::VPRORVD
                ),
                BinOp::Ror
            ),
            8
        );
        // Truncating down-convert VPMOVWB (zmm→ymm): 32 words → 32 bytes.
        assert_eq!(
            inserts(&run(
                vec![v(0, 256), v(1, 512)],
                512,
                "VPMOVWB",
                &generated_avx_narrow_moves_programs::VPMOVWB,
            )),
            64,
            "32 resized lanes are copied into the zeroed full-width destination"
        );
        // Saturating VPMOVSDB (zmm dwords → xmm bytes): 16 lanes, clamped into a
        // zeroed full-width result. Without a write mask the per-lane merge
        // through the destination is skipped, so each lane is inserted once.
        let rec = run(
            vec![v(0, 128), v(1, 512)],
            512,
            "VPMOVSDB",
            &generated_avx_narrow_moves_programs::VPMOVSDB,
        );
        assert_eq!(
            inserts(&rec),
            16,
            "16 narrowed lanes are inserted once into the zeroed destination"
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Select { .. })),
            "saturating narrow clamps"
        );
        // The logical result can be narrower than the physical destination.
        // All XMM/YMM/ZMM-source forms must write the complete architectural
        // register, while their initial zero accumulator proves the high,
        // unproduced region cannot retain stale destination bits.
        for (dst_bits, src_bits, lanes) in [(128, 128, 8), (128, 256, 16), (256, 512, 32)] {
            let rec = run(
                vec![v(0, dst_bits), v(1, src_bits)],
                src_bits,
                "VPMOVUSWB",
                &generated_avx_narrow_moves_programs::VPMOVUSWB,
            );
            assert_eq!(
                inserts(&rec),
                lanes,
                "each computed lane is inserted once into the full destination"
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. }
                        if reg.id.cid == regmap::VEC_BASE && reg.bits == dst_bits
                )),
                "VPMOVUSWB writes the full {dst_bits}-bit architectural destination"
            );
            assert!(
                rec.actions.iter().any(|action| {
                    intrinsic_named(action, "vec.insert")
                        && matches!(
                            action,
                            SemanticAction::Intrinsic { args, .. }
                                if matches!(args.first(), Some(ValueRef::Imm { value: 0, bits }) if *bits == dst_bits)
                        )
                }),
                "VPMOVUSWB seeds its {dst_bits}-bit result with zero before inserting produced lanes"
            );
        }
        let memory_destination = OperandView::Memory(architectura_core::MemoryView {
            base: Some(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
            index: None,
            index_signed: false,
            displacement: 0,
            size_bits: 64,
            segment: None,
            writeback: architectura_core::Writeback::None,
            space: architectura_core::AddrSpace::Data,
        });
        let rec = record_mask(
            &MaskMock {
                ops: vec![memory_destination, v(1, 128)],
                width: 128,
                mask: Some(architectura_core::WriteMask {
                    reg: RegisterId::physical(regmap::K_BASE + 1, regmap::ARCH),
                    zeroing: false,
                }),
                broadcast: false,
            },
            &generated_avx_narrow_moves_programs::VPMOVUSWB,
        );
        assert_eq!(
            inserts(&rec),
            8,
            "memory form computes only its eight logical byte lanes"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::StoreCond { request, .. }
                        if request.data_width_bits == 8
                ))
                .count(),
            8,
            "xmm-to-m64 VPMOVUSWB emits exactly eight masked byte stores"
        );
        assert!(
            !rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::Load { .. } | SemanticAction::LoadCond { .. }
            )),
            "masked VPMOV memory destinations never read old memory"
        );
        assert!(
            !rec.actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Store { .. })),
            "masked-off lanes cannot be hidden inside a full-width store"
        );
        let stores: Vec<_> = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| {
                matches!(action, SemanticAction::StoreCond { .. }).then_some(index)
            })
            .collect();
        for (lane, &store) in stores.iter().enumerate() {
            let previous = lane
                .checked_sub(1)
                .and_then(|previous| stores.get(previous).copied())
                .map_or(0, |index| index + 1);
            assert!(
                rec.actions[previous..store].iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: BinOp::Add,
                        b: ValueRef::Imm { value, bits: 64 },
                        bits: 64,
                        ..
                    } if *value == lane as u64
                )),
                "masked stores remain in stable low-to-high address order (lane {lane})"
            );
        }
        assert!(
            !rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE
            )),
            "memory narrowing does not take the full-register merge path"
        );
        // VALIGND ymm, imm=1: 8 dword lanes rebuilt.
        assert_eq!(
            inserts(&run(
                vec![v(0, 256), v(1, 256), v(2, 256), imm(1)],
                256,
                "VALIGND",
                &generated_avx_align_programs::VALIGND
            )),
            8
        );
    }

    /// AVX-512 FP helpers lower to their dataflow-accurate named intrinsic (masked
    /// where applicable); `VFPCLASS` writes a K register.
    #[test]
    fn avx512_fp_helpers() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                512,
            ))
        };
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let imm = |x: u64| immediate(x, 8);
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 512 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let intrin = |r: &ActionRecorder, n: &str| r.actions.iter().any(|a| intrinsic_named(a, n));
        assert!(
            !intrin(
                &run(vec![v(0), v(1)], "VGETEXPPS", &VGETEXPPS),
                "x86.vgetexpps"
            ),
            "GETEXP is an exact DSL program"
        );
        assert!(
            !intrin(
                &run(vec![v(0), v(1), v(2)], "VSCALEFPS", &VSCALEFPS),
                "x86.vscalefps"
            ),
            "SCALEF is an exact DSL program"
        );
        assert!(
            !intrin(
                &run(vec![v(0), v(1), v(2), imm(2)], "VRANGEPS", &VRANGEPS),
                "x86.vrangeps"
            ),
            "VRANGE is an exact DSL program"
        );
        let rec = run(vec![k(1), v(0), imm(3)], "VFPCLASSPS", &VFPCLASSPS);
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1)),
            "VFPCLASS writes the mask register"
        );
    }

    /// SSE/AVX packed moves write the destination; scalar `UCOMISD` sets the FP
    /// compare flags; `RCPPS` emits its (opaque) reciprocal-estimate intrinsic.
    #[test]
    fn sse_moves_and_scalar_compares() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 128 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let has_intr =
            |r: &ActionRecorder, n: &str| r.actions.iter().any(|a| intrinsic_named(a, n));
        for (mn, p) in [
            (
                "MOVUPS",
                program_for("MOVUPS").expect("MOVUPS is generated"),
            ),
            (
                "MOVDQU",
                program_for("MOVDQU").expect("MOVDQU is generated"),
            ),
            ("VMOVDQU32", &VMOVDQU32),
        ] {
            assert!(
                run(vec![v(0), v(1)], mn, p)
                    .actions
                    .iter()
                    .any(|a| matches!(a, SemanticAction::WriteReg { .. })),
                "{mn} writes the destination"
            );
        }
        // UCOMISD: three lane-0 FP compares → ZF/CF/PF.
        let ucomisd = program_for("UCOMISD").expect("UCOMISD program is generated");
        let rec = run(vec![v(0), v(1)], "UCOMISD", ucomisd);
        assert!(
            has_intr(&rec, "fp.cmp.ueq")
                && has_intr(&rec, "fp.cmp.olt")
                && has_intr(&rec, "fp.cmp.uno"),
            "UCOMISD flags"
        );
        assert!(
            has_intr(&run(vec![v(0), v(1)], "RCPPS", &RCPPS), "x86.rcpps"),
            "RCPPS estimate"
        );

        // MOVSS is form-dependent: reg-reg merges lane 0 (extract + insert), while a
        // memory source loads-and-zeroes (zext, no insert).
        let mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            32,
        ));
        let regreg = run(vec![v(0), v(1)], "MOVSS", &MOVSS);
        assert!(
            regreg
                .actions
                .iter()
                .any(|a| intrinsic_named(a, "vec.insert")),
            "MOVSS reg-reg merges lane 0"
        );
        let load = run(vec![v(0), mem], "MOVSS", &MOVSS);
        assert!(
            load.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Convert { .. })),
            "MOVSS load zero-extends"
        );
    }

    /// MOVD/MOVQ pick direction by operand width; block extract/insert move a
    /// 128/256-bit lane; VBLENDM blends src1/src2 under {k} (src1 base + masked src2).
    #[test]
    fn movd_blockmove_blendm() {
        let x = |c: u32, w: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                w,
            ))
        };
        let g = |c: u32, w: u16| {
            OperandView::Register(RegisterDesc::physical(regmap::RAX + c, regmap::ARCH, w))
        };
        let imm = |v: u64| immediate(v, 8);
        let run = |ops: Vec<OperandView>, w: u16, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: w },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        // MOVD xmm, r32 → zero-extend into xmm (Convert); MOVD r32, xmm → extract (vec.extract).
        let to_xmm = run(vec![x(0, 128), g(1, 32)], 128, "MOVD", &MOVD);
        assert!(
            to_xmm
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Convert { .. })),
            "MOVD xmm,r32 zero-extends"
        );
        let from_xmm = run(vec![g(0, 32), x(1, 128)], 128, "MOVD", &MOVD);
        assert!(
            from_xmm
                .actions
                .iter()
                .any(|a| intrinsic_named(a, "vec.extract")),
            "MOVD r32,xmm extracts"
        );
        // VEXTRACTF32X4 zmm→xmm: one 128-bit block extract.
        assert!(
            run(
                vec![x(0, 128), x(1, 512), imm(2)],
                512,
                "VEXTRACTF32X4",
                program_for("VEXTRACTF32X4").expect("VEXTRACTF32X4 is generated")
            )
            .actions
            .iter()
            .any(|a| intrinsic_named(a, "vec.extract")),
            "block extract"
        );
        // VPBLENDMD: writes the destination (src1 base then masked src2 blend).
        assert!(
            run(
                vec![x(0, 512), x(1, 512), x(2, 512)],
                512,
                "VPBLENDMD",
                &VPBLENDMD
            )
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
            .count()
                >= 1,
            "VPBLENDMD writes dest"
        );
    }

    /// `CMPPS`/`CMPSS` select the FP predicate from imm8[2:0] and build a per-lane
    /// all-ones/all-zeros mask; packed does every lane, scalar only lane 0.
    #[test]
    fn sse_fp_compare_predicate() {
        let x = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let imm = |v: u64| immediate(v, 8);
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 128 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let fpc = |r: &ActionRecorder, n: &str| {
            r.actions.iter().filter(|a| intrinsic_named(a, n)).count()
        };
        // CMPPS xmm,xmm,imm=1 (LT) → 4 ordered-less-than compares (128/32).
        assert_eq!(
            fpc(
                &run(vec![x(0), x(1), imm(1)], "CMPPS", &CMPPS),
                "fp.cmp.olt"
            ),
            4,
            "CMPPS imm=1 → per-lane LT"
        );
        // imm=0 (EQ).
        assert_eq!(
            fpc(
                &run(vec![x(0), x(1), imm(0)], "CMPPS", &CMPPS),
                "fp.cmp.oeq"
            ),
            4,
            "CMPPS imm=0 → per-lane EQ"
        );
        // CMPSS scalar imm=4 (NEQ) → one unordered-not-equal compare (lane 0).
        assert_eq!(
            fpc(
                &run(vec![x(0), x(1), imm(4)], "CMPSS", &CMPSS),
                "fp.cmp.une"
            ),
            1,
            "CMPSS imm=4 → lane-0 NEQ"
        );
    }

    /// AVX-512 write-masking: `VPADDD zmm{k}{z}` blends the computed vector with
    /// the destination per the opmask (one `Select` per element lane); the
    /// unmasked (VEX / no-`{k}`) form writes every lane directly.
    #[test]
    fn avx512_writemask_blends_lanes() {
        use architectura_core::WriteMask;
        let vec = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                512,
            ))
        };
        let ops = || vec![vec(0), vec(1), vec(2)];
        let selects = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count()
        };

        // Unmasked: no per-lane blend.
        let rec = record_mask(
            &MaskMock {
                ops: ops(),
                width: 512,
                mask: None,
                broadcast: false,
            },
            program_for("VPADDD").expect("VPADDD program is generated"),
        );
        assert_eq!(
            selects(&rec),
            0,
            "unmasked VPADDD writes all lanes directly"
        );

        // Masked `{k1}{z}`: 16 dword lanes blended (512/32).
        let k1 = RegisterId::physical(regmap::K_BASE + 1, regmap::ARCH);
        let rec = record_mask(
            &MaskMock {
                ops: ops(),
                width: 512,
                mask: Some(WriteMask {
                    reg: k1,
                    zeroing: true,
                }),
                broadcast: false,
            },
            program_for("VPADDD").expect("VPADDD program is generated"),
        );
        assert_eq!(selects(&rec), 16, "masked VPADDD blends all 16 dword lanes");
        // The mask register is read to drive the blend.
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::WriteReg { .. } | SemanticAction::BinOp { .. }
            )),
            "the blend consults the opmask via shifts/reads"
        );

        // Embedded broadcast `[mem]{1to16}`: the source is one 32-bit element read
        // from memory and splatted, not a full 512-bit vector read.
        let mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            32,
        ));
        let rec = record_mask(
            &MaskMock {
                ops: vec![vec(0), vec(1), mem],
                width: 512,
                mask: None,
                broadcast: true,
            },
            program_for("VPADDD").expect("VPADDD program is generated"),
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == 32)),
            "broadcast reads a single 32-bit element"
        );
        assert!(
            !rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == 512)),
            "broadcast does not read a full 512-bit vector"
        );
    }

    /// EVEX logical D/Q mnemonics must not fall back to the unmasked VEX
    /// whole-register programs: their opmask selects 32- or 64-bit lanes, and
    /// an EVEX memory broadcast reads exactly one element.
    #[test]
    fn evex_bitwise_uses_element_writemask_and_broadcast() {
        use architectura_core::WriteMask;

        let vec = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                512,
            ))
        };
        let k1 = RegisterId::physical(regmap::K_BASE + 1, regmap::ARCH);
        let selects = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Select { .. }))
                .count()
        };

        for (mnemonic, lanes) in [
            ("VPXORD", 16),
            ("VPORD", 16),
            ("VPANDD", 16),
            ("VPANDND", 16),
            ("VPXORQ", 8),
            ("VPORQ", 8),
            ("VPANDQ", 8),
            ("VPANDNQ", 8),
        ] {
            let program = program_for(mnemonic).expect("EVEX program is generated");
            let rec = record_mask(
                &MaskMock {
                    ops: vec![vec(0), vec(1), vec(2)],
                    width: 512,
                    mask: Some(WriteMask {
                        reg: k1,
                        zeroing: true,
                    }),
                    broadcast: false,
                },
                program,
            );
            assert_eq!(
                selects(&rec),
                lanes,
                "{mnemonic} must blend at its architectural element width"
            );
        }

        for (mnemonic, elem_bits) in [("VPXORD", 32), ("VPANDNQ", 64)] {
            let program = program_for(mnemonic).expect("EVEX program is generated");
            let mem = OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                elem_bits,
            ));
            let rec = record_mask(
                &MaskMock {
                    ops: vec![vec(0), vec(1), mem],
                    width: 512,
                    mask: None,
                    broadcast: true,
                },
                program,
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load { request, .. }
                        if request.data_width_bits == elem_bits
                )),
                "{mnemonic} broadcast must read one {elem_bits}-bit element"
            );
            assert!(
                !rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load { request, .. }
                        if request.data_width_bits == 512
                )),
                "{mnemonic} broadcast must not read the whole vector"
            );
        }
    }

    /// AMX integer dot products write the accumulator, and tile loads
    /// read configured rows and write the destination tile.
    #[test]
    fn amx_tiles_dataflow() {
        let tmm = |i: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::TMM_BASE + i,
                regmap::ARCH,
                8192,
            ))
        };
        let writes_tile = |rec: &ActionRecorder, i: u32| {
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::TMM_BASE + i))
        };

        // TDPBSSD tmm0, tmm1, tmm2 accumulates into tmm0.
        let insn = MockInsn {
            ops: vec![tmm(0), tmm(1), tmm(2)],
            width: 8192,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("TDPBSSD", Pattern::Nop, OpKind::None, Default::default())
                .program(&TDPBSSD),
        );
        assert!(
            rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp {
                    op: BinOp::Mul,
                    bits: 32,
                    ..
                }
            )),
            "TDPBSSD multiplies extended tile elements"
        );
        assert!(
            writes_tile(&rec, 0),
            "TDPBSSD accumulates into the destination tile"
        );

        // TILELOADD tmm3, [rax] — base-address dep + tile write.
        let mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            8192,
        ));
        let insn = MockInsn {
            ops: vec![tmm(3), mem],
            width: 8192,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("TILELOADD", Pattern::Nop, OpKind::None, Default::default())
                .program(&TILELOADD),
        );
        assert!(
            rec.actions
                .iter()
                .any(|action| matches!(action, SemanticAction::LoadCond { .. })),
            "TILELOADD reads configured rows"
        );
        assert!(
            writes_tile(&rec, 3),
            "TILELOADD writes the destination tile"
        );

        // TILEZERO tmm4 — writes the tile.
        let insn = MockInsn {
            ops: vec![tmm(4)],
            width: 8192,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("TILEZERO", Pattern::Nop, OpKind::None, Default::default())
                .program(&TILEZERO),
        );
        assert!(writes_tile(&rec, 4), "TILEZERO zeroes the tile");

        // TILERELEASE clobbers all 8 tiles (SDM: every tile returns to INIT).
        // Real no-operand iced instructions use the mode-width fallback rather
        // than inventing an invalid zero-bit dominant width.
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem(
                "TILERELEASE",
                Pattern::Nop,
                OpKind::None,
                Default::default(),
            )
            .program(&TILERELEASE),
        );
        // The generated route writes each of the eight 8192-bit tiles.
        let tiles: std::collections::BTreeSet<u32> = rec
            .actions
            .iter()
            .filter_map(|a| match a {
                SemanticAction::WriteReg { reg, .. }
                    if (regmap::TMM_BASE..regmap::TMM_BASE + 8).contains(&reg.id.cid)
                        && reg.bits == 8192 =>
                {
                    Some(reg.id.cid)
                }
                _ => None,
            })
            .collect();
        assert_eq!(tiles.len(), 8, "TILERELEASE clobbers all 8 tiles");
    }

    #[test]
    fn opaque_fidelity_distinguishes_implementation_and_hidden_state() {
        let approximation = first_authored_opaque(&RCPPS);
        assert_eq!(
            approximation.reason,
            OpaqueReasonCode::ImplementationDefined
        );
        assert_eq!(
            approximation.fidelity.determinism,
            DeterminismClass::ImplementationDefined
        );
        assert!(approximation
            .fidelity
            .choice_kinds
            .contains(ChoiceKinds::IMPLEMENTATION_DEFINED));
        assert_eq!(
            approximation.outputs[0].state,
            architectura_core::OpaqueOutputState::Unknown
        );
        assert!(!approximation.volatile);

        let transcendental =
            first_authored_opaque(program_for("FSINCOS").expect("FSINCOS has an authored route"));
        assert_eq!(
            transcendental.reason,
            OpaqueReasonCode::ImplementationDefined
        );
        assert_eq!(
            transcendental.fidelity.determinism,
            DeterminismClass::ImplementationDefined
        );
        assert_eq!(transcendental.identity.revision, 1);
        assert_eq!(transcendental.outputs.len(), 3);
        assert_eq!(
            transcendental.outputs[0].state,
            architectura_core::OpaqueOutputState::Unknown
        );
        assert!(transcendental.registers.is_empty());
        assert!(!transcendental
            .fidelity
            .facets
            .contains(ObservableFacets::FLAGS));
        assert!(!transcendental.volatile);
    }

    /// A tiny evaluator over a recorded action stream — enough to *execute* the
    /// integer programs (BinOp/Convert over Temp/Imm/Reg refs) and read back the
    /// value written to register `out_cid`, given concrete input register values.
    fn eval_stream(rec: &ActionRecorder, inputs: &[(u32, u64)], out_cid: u32) -> u64 {
        use std::collections::HashMap;
        let regs: HashMap<u32, u64> = inputs.iter().copied().collect();
        let mut temps: HashMap<u32, u64> = HashMap::new();
        let m = |bits: u16| {
            if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            }
        };
        let val = |vr: &ValueRef, temps: &HashMap<u32, u64>| -> u64 {
            match vr {
                ValueRef::Temp(t) => *temps.get(t).unwrap_or(&0),
                ValueRef::Imm { value, bits } => value & m(*bits),
                ValueRef::WideImm { limbs, bits } => limbs.first().copied().unwrap_or(0) & m(*bits),
                ValueRef::Reg(reg) => *regs.get(&reg.id.cid).unwrap_or(&0),
                ValueRef::Choice(_) => 0,
            }
        };
        let mut out = 0u64;
        for a in &rec.actions {
            match a {
                SemanticAction::BinOp {
                    dst,
                    op,
                    a,
                    b,
                    bits,
                } => {
                    let (x, y, mm) = (val(a, &temps), val(b, &temps), m(*bits));
                    let sh = y & 63;
                    let r = match op {
                        BinOp::Add => x.wrapping_add(y),
                        BinOp::Sub => x.wrapping_sub(y),
                        BinOp::And => x & y,
                        BinOp::Or => x | y,
                        BinOp::Xor => x ^ y,
                        BinOp::AndNot => x & !y,
                        BinOp::Shl => {
                            if y >= *bits as u64 {
                                0
                            } else {
                                x << sh
                            }
                        }
                        BinOp::LShr => {
                            if y >= *bits as u64 {
                                0
                            } else {
                                x >> sh
                            }
                        }
                        // A silent `_ => 0` here made an unmodelled op evaluate
                        // to zero and the assertion pass or fail for the wrong
                        // reason. Fail loudly instead.
                        other => panic!("eval_stream: unmodelled binop {other:?}"),
                    } & mm;
                    temps.insert(*dst, r);
                }
                SemanticAction::UnOp { dst, op, a, bits } => {
                    let (x, mm) = (val(a, &temps), m(*bits));
                    let r = match op {
                        architectura_core::UnOp::Not => !x,
                        architectura_core::UnOp::Neg => 0u64.wrapping_sub(x),
                        architectura_core::UnOp::Popcnt => u64::from((x & mm).count_ones()),
                        other => panic!("eval_stream: unmodelled unop {other:?}"),
                    } & mm;
                    temps.insert(*dst, r);
                }
                SemanticAction::Convert {
                    dst,
                    kind,
                    a,
                    to_bits,
                } => {
                    let x = val(a, &temps);
                    let r = match kind {
                        crate::record::ConvertKind::Trunc | crate::record::ConvertKind::Zext => {
                            x & m(*to_bits)
                        }
                        crate::record::ConvertKind::Sext => x, // (sign-extend not needed by these programs)
                    };
                    temps.insert(*dst, r);
                }
                SemanticAction::Compare { dst, op, a, b } => {
                    let (x, y) = (val(a, &temps), val(b, &temps));
                    let r = match op {
                        CmpOp::Eq => (x == y) as u64,
                        CmpOp::Ne => (x != y) as u64,
                        CmpOp::ULt => (x < y) as u64,
                        CmpOp::UGt => (x > y) as u64,
                        _ => 0,
                    };
                    temps.insert(*dst, r);
                }
                SemanticAction::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    let chosen = if val(cond, &temps) != 0 {
                        if_true
                    } else {
                        if_false
                    };
                    temps.insert(*dst, val(chosen, &temps));
                }
                SemanticAction::WriteReg { reg, value, .. } if reg.id.cid == out_cid => {
                    out = val(value, &temps);
                }
                _ => {}
            }
        }
        out
    }

    #[derive(Clone, Copy)]
    struct ConcreteValue {
        raw: u128,
        bits: u16,
    }

    struct DivOutcome {
        faulted: bool,
        writes: Vec<(RegisterDesc, u128)>,
    }

    impl DivOutcome {
        fn written(&self, cid: u32) -> Option<u128> {
            self.writes.iter().rev().find_map(|(reg, value)| {
                (reg.id == RegisterId::physical(cid, regmap::ARCH)).then_some(*value)
            })
        }
    }

    /// Concrete evaluator for the integer/guard subset used by DIV and IDIV.
    /// Keeping this against the recorded neutral stream verifies the actual
    /// pre-backend contract, including 128-bit dividends and fault cut points.
    fn eval_div_stream(rec: &ActionRecorder, inputs: &[(u32, u128, u16)]) -> DivOutcome {
        use std::collections::HashMap;

        fn mask(bits: u16) -> u128 {
            match bits {
                0 => 0,
                128.. => u128::MAX,
                bits => (1_u128 << bits) - 1,
            }
        }
        fn signed(value: ConcreteValue) -> i128 {
            let raw = value.raw & mask(value.bits);
            if value.bits >= 128 {
                raw as i128
            } else if value.bits != 0 && raw & (1_u128 << (value.bits - 1)) != 0 {
                (raw | !mask(value.bits)) as i128
            } else {
                raw as i128
            }
        }

        let mut temps: HashMap<u32, ConcreteValue> = HashMap::new();
        let value = |reference: &ValueRef, temps: &HashMap<u32, ConcreteValue>| match reference {
            ValueRef::Temp(temp) => *temps.get(temp).expect("defined DIV temporary"),
            ValueRef::Imm { value, bits } => ConcreteValue {
                raw: u128::from(*value) & mask(*bits),
                bits: *bits,
            },
            ValueRef::WideImm { limbs, bits } => ConcreteValue {
                raw: limbs
                    .iter()
                    .take(2)
                    .enumerate()
                    .fold(0_u128, |raw, (index, limb)| {
                        raw | (u128::from(*limb) << (index * 64))
                    })
                    & mask(*bits),
                bits: *bits,
            },
            ValueRef::Reg(reg) => {
                let (_, raw, bits) = inputs
                    .iter()
                    .find(|(cid, _, _)| *cid == reg.id.cid)
                    .copied()
                    .unwrap_or((reg.id.cid, 0, reg.bits));
                let offset = u32::from(reg.id.offset);
                let available = bits.saturating_sub(reg.id.offset);
                let access_bits = reg.bits.min(available);
                ConcreteValue {
                    raw: raw.checked_shr(offset).unwrap_or(0) & mask(access_bits),
                    bits: reg.bits,
                }
            }
            ValueRef::Choice(spec) => ConcreteValue {
                raw: 0,
                bits: spec.request.bits,
            },
        };

        let mut outcome = DivOutcome {
            faulted: false,
            writes: Vec::new(),
        };
        for action in &rec.actions {
            match action {
                SemanticAction::BinOp {
                    dst,
                    op,
                    a,
                    b,
                    bits,
                } => {
                    let (a, b) = (value(a, &temps), value(b, &temps));
                    let count = u32::try_from(b.raw).unwrap_or(u32::MAX);
                    let raw = match op {
                        BinOp::Add => a.raw.wrapping_add(b.raw),
                        BinOp::Sub => a.raw.wrapping_sub(b.raw),
                        BinOp::Mul => a.raw.wrapping_mul(b.raw),
                        BinOp::UDiv => a.raw / b.raw,
                        BinOp::SDiv => signed(a).checked_div(signed(b)).unwrap_or_else(|| {
                            panic!(
                                "DIV program failed to sanitize backend overflow: {:#x}/{}",
                                a.raw,
                                signed(b)
                            )
                        }) as u128,
                        BinOp::URem => a.raw % b.raw,
                        BinOp::SRem => signed(a).checked_rem(signed(b)).unwrap_or_else(|| {
                            panic!(
                                "DIV program failed to sanitize backend overflow: {:#x}%{}",
                                a.raw,
                                signed(b)
                            )
                        }) as u128,
                        BinOp::And => a.raw & b.raw,
                        BinOp::Or => a.raw | b.raw,
                        BinOp::Xor => a.raw ^ b.raw,
                        BinOp::AndNot => a.raw & !b.raw,
                        BinOp::Shl => a.raw.checked_shl(count).unwrap_or(0),
                        BinOp::LShr => a.raw.checked_shr(count).unwrap_or(0),
                        BinOp::AShr => signed(a).checked_shr(count).unwrap_or(0) as u128,
                        other => panic!("unexpected DIV binop {other:?}"),
                    } & mask(*bits);
                    temps.insert(*dst, ConcreteValue { raw, bits: *bits });
                }
                SemanticAction::UnOp { dst, op, a, bits } => {
                    let a = value(a, &temps);
                    let raw = match op {
                        architectura_core::UnOp::Neg => 0u128.wrapping_sub(a.raw),
                        architectura_core::UnOp::Not => !a.raw,
                        other => panic!("unexpected DIV unop {other:?}"),
                    } & mask(*bits);
                    temps.insert(*dst, ConcreteValue { raw, bits: *bits });
                }
                SemanticAction::Compare { dst, op, a, b } => {
                    let (a, b) = (value(a, &temps), value(b, &temps));
                    let result = match op {
                        CmpOp::Eq => a.raw == b.raw,
                        CmpOp::Ne => a.raw != b.raw,
                        CmpOp::ULt => a.raw < b.raw,
                        CmpOp::ULe => a.raw <= b.raw,
                        CmpOp::UGt => a.raw > b.raw,
                        CmpOp::UGe => a.raw >= b.raw,
                        CmpOp::SLt => signed(a) < signed(b),
                        CmpOp::SLe => signed(a) <= signed(b),
                        CmpOp::SGt => signed(a) > signed(b),
                        CmpOp::SGe => signed(a) >= signed(b),
                        other => panic!("unexpected DIV comparison {other:?}"),
                    };
                    temps.insert(
                        *dst,
                        ConcreteValue {
                            raw: u128::from(result),
                            bits: 1,
                        },
                    );
                }
                SemanticAction::Convert {
                    dst,
                    kind,
                    a,
                    to_bits,
                } => {
                    let a = value(a, &temps);
                    let raw = match kind {
                        crate::record::ConvertKind::Trunc | crate::record::ConvertKind::Zext => {
                            a.raw
                        }
                        crate::record::ConvertKind::Sext => signed(a) as u128,
                    } & mask(*to_bits);
                    temps.insert(
                        *dst,
                        ConcreteValue {
                            raw,
                            bits: *to_bits,
                        },
                    );
                }
                SemanticAction::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    let chosen = if value(cond, &temps).raw != 0 {
                        if_true
                    } else {
                        if_false
                    };
                    temps.insert(*dst, value(chosen, &temps));
                }
                SemanticAction::TrapIf { cond, .. } if value(cond, &temps).raw != 0 => {
                    outcome.faulted = true;
                    break;
                }
                SemanticAction::WriteReg {
                    reg, value: src, ..
                } => {
                    outcome
                        .writes
                        .push((*reg, value(src, &temps).raw & mask(reg.bits)));
                }
                SemanticAction::WriteRegCond {
                    reg,
                    value: src,
                    cond,
                    ..
                } => {
                    if value(cond, &temps).raw != 0 {
                        outcome
                            .writes
                            .push((*reg, value(src, &temps).raw & mask(reg.bits)));
                    }
                }
                SemanticAction::Choice { .. } | SemanticAction::TrapIf { .. } => {}
                other => panic!("unexpected DIV action {other:?}"),
            }
        }
        outcome
    }

    /// `PDEP`/`PEXT` decompose into a bit loop over the operand width — verified by
    /// *executing* the recorded stream against reference implementations.
    #[test]
    fn pdep_pext_execute_correctly() {
        fn ref_pext(src: u64, mask: u64) -> u64 {
            let (mut res, mut k) = (0u64, 0);
            for i in 0..64 {
                if (mask >> i) & 1 == 1 {
                    res |= ((src >> i) & 1) << k;
                    k += 1;
                }
            }
            res
        }
        fn ref_pdep(src: u64, mask: u64) -> u64 {
            let (mut res, mut k) = (0u64, 0);
            for i in 0..64 {
                if (mask >> i) & 1 == 1 {
                    res |= ((src >> k) & 1) << i;
                    k += 1;
                }
            }
            res
        }
        let r = |c: u32| OperandView::Register(RegisterDesc::physical(c, regmap::ARCH, 64));
        let insn = MockInsn {
            ops: vec![r(regmap::RAX), r(regmap::RBX), r(regmap::RCX)],
            width: 64,
        };
        let cases = [
            (0xF0F0_F0F0_F0F0_F0F0u64, 0x00FF_00FF_00FF_00FFu64),
            (0x1234_5678_9ABC_DEF0, 0xAAAA_5555_3333_CCCC),
            (0xFFFF_FFFF_FFFF_FFFF, 0x1),
            (0x1, 0xFFFF_FFFF_FFFF_FFFF),
        ];
        for (src, mask) in cases {
            // op1 = RBX = src, op2 = RCX = mask; result written to RAX (cid 0).
            let inputs = [(regmap::RBX, src), (regmap::RCX, mask)];
            let (_, pext) = record(
                &insn,
                &SemEntry::sem("PEXT", Pattern::Nop, OpKind::None, Default::default())
                    .program(&PEXT),
            );
            assert_eq!(
                eval_stream(&pext, &inputs, regmap::RAX),
                ref_pext(src, mask),
                "PEXT({src:#x},{mask:#x})"
            );
            let (_, pdep) = record(
                &insn,
                &SemEntry::sem("PDEP", Pattern::Nop, OpKind::None, Default::default())
                    .program(&PDEP),
            );
            assert_eq!(
                eval_stream(&pdep, &inputs, regmap::RAX),
                ref_pdep(src, mask),
                "PDEP({src:#x},{mask:#x})"
            );
        }
    }

    /// `VPGATHERDD` builds a per-lane address from the *vector* index, loads each
    /// lane under the mask, and zeroes the mask register.
    #[test]
    fn vpgather_per_lane() {
        let vec = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let mem = OperandView::Memory(architectura_core::MemoryView {
            base: Some(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
            index: Some((
                RegisterDesc::physical(regmap::VEC_BASE + 2, regmap::ARCH, 256),
                4,
            )),
            index_signed: false,
            displacement: 0,
            size_bits: 32,
            segment: None,
            writeback: architectura_core::Writeback::None,
            space: architectura_core::AddrSpace::Data,
        });
        // VPGATHERDD ymm0, [rax + ymm2*4], ymm1  →  8 lanes (256/32).
        let insn = MockInsn {
            ops: vec![vec(0), mem.clone(), vec(1)],
            width: 256,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("VPGATHERDD", Pattern::Nop, OpKind::None, Default::default())
                .program(&VPGATHERDD),
        );
        assert!(matches!(
            rec.actions.first(),
            Some(SemanticAction::Transaction {
                model: TransactionModel::Progressive
            })
        ));
        assert!(matches!(
            rec.actions.get(1),
            Some(SemanticAction::Progress {
                model: ProgressModel::CanonicalPrefix
            })
        ));
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::LoadCond { .. }))
                .count(),
            8,
            "one predicated load per lane"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count(),
            9,
            "eight lanes are mask-predicated and one choice selects mask normalization"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE)),
            "gather writes the destination"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE + 1)),
            "gather zeroes the mask register"
        );
        let loads: Vec<_> = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| {
                matches!(action, SemanticAction::LoadCond { .. }).then_some(index)
            })
            .collect();
        // A VEX gather publishes its initial restart mask before any lane can fault.
        let mut commits = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, action)| matches!(action, SemanticAction::Commit).then_some(i));
        let initial_commit = commits.next().expect("initial restart-mask checkpoint");
        assert!(initial_commit < loads[0]);
        assert!(rec.actions[..initial_commit].iter().any(|action| {
            matches!(action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == regmap::VEC_BASE + 1)
        }));
        assert_eq!(commits.count(), loads.len(), "one checkpoint per lane");
        for (lane, &load) in loads.iter().enumerate() {
            let next_load = loads.get(lane + 1).copied().unwrap_or(rec.actions.len());
            let destination_write = rec.actions[load + 1..next_load]
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == regmap::VEC_BASE))
                .map(|offset| load + 1 + offset)
                .expect("a completed gather lane publishes its destination element");
            let mask_write = rec.actions[destination_write + 1..next_load]
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE + 1))
                .map(|offset| destination_write + 1 + offset)
                .expect("a completed gather lane clears its restart-mask element");
            let commit = rec.actions[mask_write + 1..next_load]
                .iter()
                .position(|action| matches!(action, SemanticAction::Commit))
                .map(|offset| mask_write + 1 + offset)
                .expect("a gather lane commits only after destination and mask state");
            assert!(
                load < destination_write && destination_write < mask_write && mask_write < commit,
                "lane {lane}: a faulting load must precede every visible lane update"
            );
        }

        // EVEX VPGATHERDD has only the explicit destination and VSIB memory
        // operands; the restart mask lives in the instruction decorator. Both
        // merge and zero policy must retain predicated faulting loads and only
        // publish destination/mask state after a successful lane.
        use architectura_core::WriteMask;
        let k1 = RegisterId::physical(regmap::K_BASE + 1, regmap::ARCH);
        for zeroing in [false, true] {
            let rec = record_mask(
                &MaskMock {
                    ops: vec![vec(0), mem.clone()],
                    width: 256,
                    mask: Some(WriteMask { reg: k1, zeroing }),
                    broadcast: false,
                },
                &VPGATHERDD,
            );
            assert!(matches!(
                rec.actions.first(),
                Some(SemanticAction::Transaction {
                    model: TransactionModel::Progressive
                })
            ));
            assert!(matches!(
                rec.actions.get(1),
                Some(SemanticAction::Progress {
                    model: ProgressModel::CanonicalPrefix
                })
            ));
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::LoadCond { .. }))
                    .count(),
                8,
                "EVEX gather issues one conditional load per lane"
            );
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Load { .. }))
                    .count(),
                0,
                "masked-off EVEX lanes cannot fault through an unconditional load"
            );
            let zero_fallbacks = rec
                .actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::Select {
                            if_false: ValueRef::Imm { value: 0, bits: 32 },
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(
                zero_fallbacks,
                if zeroing { 8 } else { 0 },
                "EVEX merge/zero policy selects the correct masked-off lane value"
            );

            let loads: Vec<_> = rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(index, action)| {
                    matches!(action, SemanticAction::LoadCond { .. }).then_some(index)
                })
                .collect();
            for (lane, &load) in loads.iter().enumerate() {
                let next_load = loads.get(lane + 1).copied().unwrap_or(rec.actions.len());
                let destination_write = rec.actions[load + 1..next_load]
                    .iter()
                    .position(|action| matches!(action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == regmap::VEC_BASE))
                    .map(|offset| load + 1 + offset)
                    .expect("a completed EVEX gather lane publishes its destination");
                let mask_write = rec.actions[destination_write + 1..next_load]
                    .iter()
                    .position(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
                    .map(|offset| destination_write + 1 + offset)
                    .expect("a completed EVEX gather lane clears its restart-mask bit");
                let commit = rec.actions[mask_write + 1..next_load]
                    .iter()
                    .position(|action| matches!(action, SemanticAction::Commit))
                    .map(|offset| mask_write + 1 + offset)
                    .expect("an EVEX gather lane commits after both visible writes");
                assert!(
                    load < destination_write
                        && destination_write < mask_write
                        && mask_write < commit,
                    "EVEX lane {lane}: the load precedes destination, mask, and commit"
                );
            }
        }
    }

    /// `VPSCATTERDD [base+vindex*4]{k1}, zmm` stores each lane *conditionally* on
    /// its `{k1}` bit — never an unconditional store (masked-off lanes must not
    /// write memory) — and zeroes the mask register on completion.
    #[test]
    fn vpscatter_conditional_store() {
        use architectura_core::WriteMask;
        let mem = OperandView::Memory(architectura_core::MemoryView {
            base: Some(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
            index: Some((
                RegisterDesc::physical(regmap::VEC_BASE + 2, regmap::ARCH, 512),
                4,
            )),
            index_signed: false,
            displacement: 0,
            size_bits: 32,
            segment: None,
            writeback: architectura_core::Writeback::None,
            space: architectura_core::AddrSpace::Data,
        });
        let src = OperandView::Register(RegisterDesc::physical(
            regmap::VEC_BASE + 1,
            regmap::ARCH,
            512,
        ));
        let k1 = RegisterId::physical(regmap::K_BASE + 1, regmap::ARCH);
        let insn = MaskMock {
            ops: vec![mem, src],
            width: 512,
            mask: Some(WriteMask {
                reg: k1,
                zeroing: false,
            }),
            broadcast: false,
        };
        let rec = record_mask(&insn, &VPSCATTERDD);
        assert!(matches!(
            rec.actions.first(),
            Some(SemanticAction::Transaction {
                model: TransactionModel::Progressive
            })
        ));
        assert!(matches!(
            rec.actions.get(1),
            Some(SemanticAction::Progress {
                model: ProgressModel::CanonicalPrefix
            })
        ));
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::StoreCond { .. }))
                .count(),
            16,
            "one predicated store per lane (512/32)"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Store { .. }))
                .count(),
            0,
            "scatter never issues an unconditional store"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1)),
            "scatter zeroes the {{k1}} mask register"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Commit))
                .count(),
            16,
            "each completed lane is an architectural checkpoint"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
                .count(),
            17,
            "each lane publishes restart progress and successful completion clears unused mask bits"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: Bin::AndNot,
                        ..
                    }
                ))
                .count(),
            16,
            "each lane clears exactly its own completion bit from the running mask"
        );

        let stores: Vec<_> = rec
            .actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| {
                matches!(action, SemanticAction::StoreCond { .. }).then_some(index)
            })
            .collect();
        for (lane, &store) in stores.iter().enumerate() {
            let next_store = stores.get(lane + 1).copied().unwrap_or(rec.actions.len());
            let mask_write = rec.actions[store + 1..next_store]
                .iter()
                .position(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
                .map(|offset| store + 1 + offset)
                .expect("each lane publishes its updated restart mask");
            let commit = rec.actions[mask_write + 1..next_store]
                .iter()
                .position(|action| matches!(action, SemanticAction::Commit))
                .map(|offset| mask_write + 1 + offset)
                .expect("each lane commits only after its mask bit is cleared");
            assert!(store < mask_write && mask_write < commit);
        }

        assert!(program_for("VPSCATTERQD").is_some());
        let qd_mem = OperandView::Memory(architectura_core::MemoryView {
            base: Some(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
            index: Some((
                RegisterDesc::physical(regmap::VEC_BASE + 2, regmap::ARCH, 128),
                4,
            )),
            index_signed: false,
            displacement: 0,
            size_bits: 32,
            segment: None,
            writeback: architectura_core::Writeback::None,
            space: architectura_core::AddrSpace::Data,
        });
        let qd_src = OperandView::Register(RegisterDesc::physical(
            regmap::VEC_BASE + 1,
            regmap::ARCH,
            128,
        ));
        let qd = MaskMock {
            ops: vec![qd_mem, qd_src],
            width: 128,
            mask: Some(WriteMask {
                reg: k1,
                zeroing: false,
            }),
            broadcast: false,
        };
        let qd_rec = record_mask(&qd, &VPSCATTERQD);
        assert_eq!(
            qd_rec
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::StoreCond { .. }))
                .count(),
            2,
            "VL=128 VPSCATTERQD consumes two qword indices and only two low source dwords"
        );
        assert_eq!(
            qd_rec
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Commit))
                .count(),
            2
        );
    }

    /// AVX packed FP is width-generic (`ymm` = 8 fp ops, `zmm` = 16), maskable,
    /// and broadcast-aware — one program per mnemonic serves every width.
    #[test]
    fn avx_packed_fp_width_generic() {
        let v = |c: u32, bits: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                bits,
            ))
        };
        let fpops = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| {
                    matches!(a, SemanticAction::FpBinOp { op: FpOp::Add, .. })
                        || a.intrinsic_name() == Some("fp.add")
                })
                .count()
        };
        // 256-bit VADDPS → 8 lanes.
        let rec = record_mask(
            &MaskMock {
                ops: vec![v(0, 256), v(1, 256), v(2, 256)],
                width: 256,
                mask: None,
                broadcast: false,
            },
            &generated_avx_packed_fp_programs::VADDPS,
        );
        assert_eq!(fpops(&rec), 8, "VADDPS ymm folds 8 float lanes");
        // 512-bit VADDPS → 16 lanes, same program.
        let rec = record_mask(
            &MaskMock {
                ops: vec![v(0, 512), v(1, 512), v(2, 512)],
                width: 512,
                mask: None,
                broadcast: false,
            },
            &generated_avx_packed_fp_programs::VADDPS,
        );
        assert_eq!(fpops(&rec), 16, "VADDPS zmm folds 16 float lanes");
    }

    /// Shuffles/permutes build one output lane each; `VPSHUFB` also zeroes per the
    /// control byte's high bit (imm-controlled forms use an emit-time index, the
    /// vector-controlled forms a runtime shift).
    #[test]
    fn avx_shuffles_permutes() {
        let v = |c: u32, bits: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                bits,
            ))
        };
        let imm = |x: u64| immediate(x, 8);
        let inserts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.insert"))
                .count()
        };
        let run = |ops: Vec<OperandView>, w: u16, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: w },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        // VPSHUFD xmm: 4 dword lanes (imm control).
        assert_eq!(
            inserts(&run(
                vec![v(0, 128), v(1, 128), imm(0x1B)],
                128,
                "VPSHUFD",
                &VPSHUFD
            )),
            4
        );
        // VPSHUFB xmm: 16 byte lanes, each with a zeroing select (vector control).
        let rec = run(
            vec![v(0, 128), v(1, 128), v(2, 128)],
            128,
            "VPSHUFB",
            &VPSHUFB,
        );
        assert_eq!(inserts(&rec), 16, "VPSHUFB builds 16 byte lanes");
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count(),
            16,
            "VPSHUFB zeroes per control bit 7"
        );
        // VPERMQ ymm: 4 qword lanes (imm); VPERMD ymm: 8 dword lanes (runtime).
        assert_eq!(
            inserts(&run(
                vec![v(0, 256), v(1, 256), imm(0x1B)],
                256,
                "VPERMQ",
                &VPERMQ
            )),
            4
        );
        assert_eq!(
            inserts(&run(
                vec![v(0, 256), v(1, 256), v(2, 256)],
                256,
                "VPERMD",
                &VPERMD
            )),
            8
        );
    }

    /// Opmask shift masks to the mask width; `KORTEST` sets `ZF` and `CF`.
    #[test]
    fn opmask_shift_and_test() {
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        // KSHIFTLW k1, k2, #3 = (k2 << 3) & 0xFFFF — the width mask drops overflow.
        let insn = MockInsn {
            ops: vec![k(1), k(2), immediate(3, 8)],
            width: 16,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("KSHIFTLW", Pattern::Nop, OpKind::None, Default::default())
                .program(program_for("KSHIFTLW").expect("KSHIFTLW program is generated")),
        );
        assert_eq!(
            eval_stream(&rec, &[(regmap::K_BASE + 2, 0xF001)], regmap::K_BASE + 1),
            (0xF001u64 << 3) & 0xFFFF,
            "KSHIFTLW keeps only the low 16 bits"
        );

        // KORTESTW writes both ZF and CF.
        let insn = MockInsn {
            ops: vec![k(1), k(2)],
            width: 16,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("KORTESTW", Pattern::Nop, OpKind::None, Default::default())
                .program(program_for("KORTESTW").expect("KORTESTW is generated")),
        );
        let wrote = |cid: u32| {
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
        };
        assert!(wrote(regmap::ZF), "KORTEST sets ZF");
        assert!(wrote(regmap::CF), "KORTEST sets CF");
    }

    /// `KTEST` sets `ZF = (k1 & k2)==0` and `CF = (k1 & ~k2)==0` (an `And` and an
    /// `AndNot`, vs `KORTEST`'s `Or`); `VPMULLQ` multiplies 64-bit lanes.
    #[test]
    fn ktest_and_vpmullq() {
        use architectura_core::BinOp;
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let (_, rec) = record(
            &MockInsn {
                ops: vec![k(1), k(2)],
                width: 16,
            },
            &SemEntry::sem("KTESTW", Pattern::Nop, OpKind::None, Default::default())
                .program(program_for("KTESTW").expect("KTESTW is generated")),
        );
        let wrote = |cid: u32| {
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
        };
        let has_op = |op: BinOp| {
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op: got, .. } if *got == op))
        };
        assert!(
            wrote(regmap::ZF) && wrote(regmap::CF),
            "KTEST sets ZF and CF"
        );
        assert!(
            has_op(BinOp::And) && has_op(BinOp::AndNot),
            "KTEST uses AND (ZF) and ANDNOT (CF)"
        );

        // VPMULLQ ymm, ymm, ymm (VEX 3-operand): 4 qword lanes.
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let (_, rec) = record(
            &MockInsn {
                ops: vec![v(0), v(1), v(2)],
                width: 256,
            },
            &SemEntry::sem("VPMULLQ", Pattern::Nop, OpKind::None, Default::default())
                .program(&generated_avx_mul_programs::VPMULLQ),
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Mul, .. }))
                .count(),
            4,
            "VPMULLQ multiplies all 4 qword lanes"
        );
    }

    /// `KANDN` is routed to a program (not the `AndNot` pattern, whose operand
    /// order would give `k2 & ~k3` instead of the ISA's `~k2 & k3`).
    #[test]
    fn kandn_uses_swapped_andnot_program() {
        let k = |i: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + i, regmap::ARCH, 64))
        };
        let insn = MockInsn {
            ops: vec![k(1), k(2), k(3)],
            width: 64,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("KANDNW", Pattern::Nop, OpKind::None, Default::default())
                .program(&KANDNW),
        );
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::AndNot,
                    ..
                }
            )),
            "KANDN emits a (swapped) AndNot"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1)),
            "KANDN writes its destination mask k1"
        );
    }

    #[test]
    fn narrow_opmask_logic_uses_suffix_width() {
        let k = |i: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + i, regmap::ARCH, 64))
        };
        let insn = MockInsn {
            ops: vec![k(1), k(2), k(3)],
            width: 64,
        };
        let cases = [
            ("KANDB", BinOp::And, 8),
            ("KANDW", BinOp::And, 16),
            ("KANDD", BinOp::And, 32),
            ("KANDNB", BinOp::AndNot, 8),
            ("KANDNW", BinOp::AndNot, 16),
            ("KANDND", BinOp::AndNot, 32),
            ("KORB", BinOp::Or, 8),
            ("KORW", BinOp::Or, 16),
            ("KORD", BinOp::Or, 32),
            ("KXORB", BinOp::Xor, 8),
            ("KXORW", BinOp::Xor, 16),
            ("KXORD", BinOp::Xor, 32),
        ];

        for (mnemonic, operation, bits) in cases {
            let program = program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} must use a suffix-width program"));
            let (_, rec) = record(
                &insn,
                &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op,
                        bits: actual_bits,
                        ..
                    } if *op == operation && *actual_bits == bits
                )),
                "{mnemonic} must compute at {bits} bits"
            );
        }
    }

    /// `DIV r/m64` (wide form): two guarded #DE faults, unsigned div/rem, RAX/RDX
    /// writes, and six undefined flags — all from data.
    #[test]
    fn div_program_wide_form() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RCX, 64)],
            width: 64,
        };
        let entry =
            SemEntry::sem("DIV", Pattern::Nop, OpKind::None, Default::default()).program(&DIV);
        let (_, rec) = record(&insn, &entry);

        let trap_count = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::TrapIf { .. }))
            .count();
        assert_eq!(trap_count, 1, "one #DE guard combines both fault causes");
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::UDiv,
                ..
            }
        )));
        assert!(rec.actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::URem,
                ..
            }
        )));
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX)
        ));
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RDX)
        ));
        // The unspecified policy writes six distinct choices. The preserve
        // policy skips those writes.
        let undef_flag_writes = rec
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::WriteRegCond {
                        value: ValueRef::Choice(_),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            undef_flag_writes, 6,
            "all six status flags are left undefined"
        );
        let choice_ids = rec
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteRegCond {
                    value: ValueRef::Choice(spec),
                    ..
                } => Some(spec.id),
                _ => None,
            })
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(choice_ids.len(), 6, "undefined flags choose independently");
    }

    /// `DIV r/m8` (emit-time 8-bit branch): quotient→AL, remainder→AH.
    #[test]
    fn div_program_byte_form_selected_by_static_if() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RCX, 8)],
            width: 8,
        };
        let entry =
            SemEntry::sem("DIV", Pattern::Nop, OpKind::None, Default::default()).program(&DIV);
        let (_, rec) = record(&insn, &entry);

        // The byte form composes AH:AL and commits the 16-bit AX result once,
        // after the fault guard.
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. }
                if reg.id.cid == regmap::RAX && reg.id.offset == 0 && reg.bits == 16)),
            "the 8-bit form writes the quotient and remainder as AX"
        );
        // The single guard combines divisor-zero and quotient-overflow.
        let trap_count = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::TrapIf { .. }))
            .count();
        assert_eq!(trap_count, 1);
    }

    #[test]
    fn div_and_idiv_match_architectural_success_and_fault_cases() {
        let record_div = |mnemonic: &'static str, width, program: &'static SemProgram| {
            record(
                &MockInsn {
                    ops: vec![reg(regmap::RCX, width)],
                    width,
                },
                &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            )
            .1
        };
        let low64 = |value: i128| (value as u128) & u128::from(u64::MAX);

        let unsigned = record_div("DIV", 64, &DIV);
        let normal = eval_div_stream(
            &unsigned,
            &[
                (regmap::RAX, 100, 64),
                (regmap::RDX, 0, 64),
                (regmap::RCX, 7, 64),
            ],
        );
        assert!(!normal.faulted);
        assert_eq!(normal.written(regmap::RAX), Some(14));
        assert_eq!(normal.written(regmap::RDX), Some(2));

        for (name, inputs) in [
            (
                "zero divisor",
                [
                    (regmap::RAX, 100, 64),
                    (regmap::RDX, 0, 64),
                    (regmap::RCX, 0, 64),
                ],
            ),
            (
                "unsigned quotient overflow",
                [
                    (regmap::RAX, 0, 64),
                    (regmap::RDX, 1, 64),
                    (regmap::RCX, 1, 64),
                ],
            ),
        ] {
            let outcome = eval_div_stream(&unsigned, &inputs);
            assert!(outcome.faulted, "DIV must #DE on {name}");
            assert!(
                outcome.writes.is_empty(),
                "DIV {name} must expose no register or flag writes"
            );
        }

        let byte = record_div("DIV", 8, &DIV);
        let normal = eval_div_stream(&byte, &[(regmap::RAX, 0x355, 16), (regmap::RCX, 0x11, 8)]);
        assert!(!normal.faulted);
        assert_eq!(
            normal.written(regmap::RAX),
            Some(0x332),
            "AH:AL receives remainder:quotient"
        );
        let byte_overflow =
            eval_div_stream(&byte, &[(regmap::RAX, 0x100, 16), (regmap::RCX, 1, 8)]);
        assert!(byte_overflow.faulted);
        assert!(byte_overflow.writes.is_empty());

        let signed_div = record_div("IDIV", 64, &IDIV);
        let normal = eval_div_stream(
            &signed_div,
            &[
                (regmap::RAX, low64(-100), 64),
                (regmap::RDX, u128::from(u64::MAX), 64),
                (regmap::RCX, 7, 64),
            ],
        );
        assert!(!normal.faulted);
        assert_eq!(normal.written(regmap::RAX), Some(low64(-14)));
        assert_eq!(normal.written(regmap::RDX), Some(low64(-2)));

        for (name, inputs) in [
            (
                "zero divisor",
                [
                    (regmap::RAX, 1, 64),
                    (regmap::RDX, 0, 64),
                    (regmap::RCX, 0, 64),
                ],
            ),
            (
                "backend MIN/-1 overflow",
                [
                    (regmap::RAX, 0, 64),
                    (regmap::RDX, 1_u128 << 63, 64),
                    (regmap::RCX, u128::from(u64::MAX), 64),
                ],
            ),
            (
                "signed target-width overflow",
                [
                    (regmap::RAX, 1_u128 << 63, 64),
                    (regmap::RDX, 0, 64),
                    (regmap::RCX, 1, 64),
                ],
            ),
        ] {
            let outcome = eval_div_stream(&signed_div, &inputs);
            assert!(outcome.faulted, "IDIV must #DE on {name}");
            assert!(
                outcome.writes.is_empty(),
                "IDIV {name} must expose no register or flag writes"
            );
        }
    }

    /// `CPUID`: one multi-output op feeds four register writes.
    #[test]
    fn cpuid_program_is_multi_output() {
        let insn = MockInsn {
            ops: vec![],
            width: 32,
        };
        let entry =
            SemEntry::sem("CPUID", Pattern::Nop, OpKind::None, Default::default()).program(&CPUID);
        let (_, rec) = record(&insn, &entry);

        let multi = rec.actions.iter().find_map(|a| match a {
            SemanticAction::IntrinsicMulti { dsts, args, .. } => Some((
                dsts.len(),
                a.intrinsic_name().expect("intrinsic name").to_string(),
                args.clone(),
                a.intrinsic_output_bits().expect("intrinsic outputs"),
                a.intrinsic_descriptor()
                    .expect("intrinsic descriptor")
                    .volatile,
            )),
            _ => None,
        });
        assert_eq!(
            multi,
            Some((
                4,
                "x86.cpuid".to_string(),
                vec![
                    ValueRef::Reg(RegisterDesc::new(id(regmap::RAX), 32)),
                    ValueRef::Reg(RegisterDesc::new(id(regmap::RCX), 32)),
                ],
                vec![32, 32, 32, 32],
                true,
            )),
            "CPUID is one volatile leaf/subleaf query with four 32-bit outputs"
        );
        let written = rec
            .actions
            .iter()
            .filter_map(|a| match a {
                SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            written,
            vec![
                (regmap::RAX, 32),
                (regmap::RBX, 32),
                (regmap::RCX, 32),
                (regmap::RDX, 32),
            ],
            "CPUID explicitly overwrites EAX/EBX/ECX/EDX and nothing else"
        );
    }

    #[test]
    fn timestamp_and_processor_id_are_explicit_architectural_inputs() {
        let none = MockInsn {
            ops: vec![],
            width: 64,
        };
        let run = |name: &'static str| {
            let program = program_for(name).expect("timestamp program is generated");
            record(
                &none,
                &SemEntry::sem(name, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            )
            .1
        };

        let rdtsc = run("RDTSC");
        let choices = rdtsc
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Choice { spec } => {
                    Some((spec.request.bits, spec.request.kind, spec.request.scope))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            choices,
            vec![(64, ChoiceKind::Environment, ChoiceScope::ProducedValue)]
        );
        assert!(
            !rdtsc
                .actions
                .iter()
                .any(|action| matches!(action, SemanticAction::Fence { .. })),
            "RDTSC itself is not ordered or serializing"
        );
        let rdtsc_writes = rdtsc
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(rdtsc_writes, vec![(regmap::RAX, 32), (regmap::RDX, 32)]);

        let rdtscp = run("RDTSCP");
        let fence = rdtscp
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action,
                    SemanticAction::Fence {
                        request: FenceRequest {
                            kind: FenceKind::Memory,
                            ordering: MemoryOrdering::Acquire,
                            scope: FenceScope::System,
                            domain: FenceDomain::FullSystem,
                            access: FenceAccess::Reads,
                            completion: FenceCompletion::CompleteAccesses,
                        }
                    }
                )
            })
            .expect("RDTSCP must complete the guaranteed prior-read edge before sampling TSC");
        let tsd_check = rdtscp
            .actions
            .iter()
            .position(|action| matches!(action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"))
            .expect("RDTSCP checks CR4.TSD at CPL > 0");
        assert!(tsd_check < fence, "a faulting RDTSCP orders nothing");
        assert!(
            !rdtscp.actions[..fence]
                .iter()
                .any(|action| matches!(action, SemanticAction::Choice { .. })),
            "RDTSCP samples TSC only after the prior-read edge"
        );
        assert_eq!(
            rdtscp
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Fence { .. }))
                .count(),
            1,
            "RDTSCP has no post-read serialization edge"
        );
        let rdtscp_choice_widths = rdtscp
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Choice { spec } => Some(spec.request.bits),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(rdtscp_choice_widths, vec![64, 32]);
        let rdtscp_writes = rdtscp
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rdtscp_writes,
            vec![(regmap::RAX, 32), (regmap::RDX, 32), (regmap::RCX, 32),]
        );

        let rdpid_insn = MockInsn {
            ops: vec![reg(regmap::RDI, 32)],
            width: 32,
        };
        let rdpid_program = program_for("RDPID").expect("RDPID program is generated");
        let (_, rdpid) = record(
            &rdpid_insn,
            &SemEntry::sem("RDPID", Pattern::Nop, OpKind::None, Default::default())
                .program(rdpid_program),
        );
        let writes = rdpid
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(writes, vec![(regmap::RDI, 64)]);
        assert!(matches!(
            rdpid.actions.first(),
            Some(SemanticAction::Choice { spec })
                if spec.request.bits == 32
                    && spec.request.kind == ChoiceKind::Environment
                    && spec.request.scope == ChoiceScope::ProducedValue
        ));
        assert!(rdpid
            .actions
            .iter()
            .any(|action| matches!(action, SemanticAction::Convert { to_bits: 32, .. })));
        assert!(std::ptr::eq(program_for("RDPID").unwrap(), rdpid_program));
    }

    #[test]
    fn mxcsr_load_store_have_real_state_and_memory_dataflow() {
        let mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            32,
        ));
        let insn = MockInsn {
            ops: vec![mem],
            width: 32,
        };
        let (_, load) = record(
            &insn,
            &SemEntry::sem("LDMXCSR", Pattern::Nop, OpKind::None, Default::default())
                .program(program_for("LDMXCSR").expect("LDMXCSR is generated")),
        );
        assert!(load.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Load { request, .. } if request.data_width_bits == 32
        )));
        assert!(load.actions.iter().any(|action| matches!(
            action,
            SemanticAction::WriteReg { reg, .. }
                if reg.id == sys_id(regmap::MXCSR) && reg.bits == 32
        )));
        assert!(
            load.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp { a: ValueRef::Reg(reg), .. }
                    if reg.id == sys_id(regmap::MXCSR_MASK) && reg.bits == 32
            )),
            "the executing CPU's valid-bit mask must feed the guard"
        );
        let guard = load
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action, SemanticAction::TrapIf { kind, .. } if kind.name == "#GP"
                )
            })
            .expect("invalid MXCSR values must retain a guarded #GP");
        let write = load
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action, SemanticAction::WriteReg { reg, .. } if reg.id == sys_id(regmap::MXCSR)
                )
            })
            .unwrap();
        assert!(
            guard < write,
            "faulting MXCSR loads must not publish a new value"
        );

        let (_, store) = record(
            &insn,
            &SemEntry::sem("STMXCSR", Pattern::Nop, OpKind::None, Default::default())
                .program(program_for("STMXCSR").expect("STMXCSR is generated")),
        );
        // The stored value is no longer the raw register: stmxcsr.pdf says "The
        // reserved bits in the MXCSR register are stored as 0s", so bits 31:16
        // are masked off on the way out and the store carries the computed
        // value. What must still hold is that MXCSR is the source of it and the
        // access is a 32-bit store.
        assert!(
            store.actions.iter().any(|action| matches!(
                action,
                SemanticAction::BinOp { op: architectura_core::BinOp::And, a: ValueRef::Reg(reg), .. }
                    if reg.id == sys_id(regmap::MXCSR) && reg.bits == 32
            )),
            "the stored value must be MXCSR masked, not the raw register"
        );
        assert!(store.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Store { request, .. } if request.data_width_bits == 32
        )));
    }
    #[test]
    fn pushf_popf_forms_preserve_width_specific_stack_and_control_masks() {
        let none = MockInsn {
            ops: vec![],
            width: 64,
        };
        for (name, bits, mask) in [
            ("PUSHF", 16, 0x7300),
            ("PUSHFD", 32, 0x3c_7300),
            ("PUSHFQ", 64, 0x3c_7300),
        ] {
            let program = program_for(name).expect("flags-stack program is generated");
            let (_, rec) = record(
                &none,
                &SemEntry::sem(name, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Store { request, .. } if request.data_width_bits == bits
                )),
                "{name} must store exactly {bits} bits"
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: BinOp::And,
                        b: ValueRef::Imm { value, bits: 64 },
                        ..
                    } if *value == mask
                )),
                "{name} must apply its RF/VM-clearing stack-image mask"
            );
        }

        // All forms clear RF on successful completion, including 16-bit POPF.
        for (name, bits, always_writable) in [
            ("POPF", 16, 0x4100),
            ("POPFD", 32, 0x24_4100),
            ("POPFQ", 64, 0x24_4100),
        ] {
            let program = program_for(name).expect("flags-stack program is generated");
            let (_, rec) = record(
                &none,
                &SemEntry::sem(name, Pattern::Nop, OpKind::None, Default::default())
                    .program(program),
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Load { request, .. } if request.data_width_bits == bits
                )),
                "{name} must load exactly {bits} bits"
            );
            assert!(
                rec.actions
                    .iter()
                    .any(|action| matches!(action, SemanticAction::Compare { op: CmpOp::ULe, .. })),
                "{name} must gate IF writes on CPL <= IOPL"
            );
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::BinOp {
                        op: BinOp::Or,
                        a: ValueRef::Imm { value, bits: 64 },
                        ..
                    } if *value == always_writable
                )),
                "{name} must expose its exact unprivileged writable control fields"
            );
            let rf_cleared = rec.actions.iter().any(|action| {
                matches!(
                    action,
                    SemanticAction::BinOp {
                        op: BinOp::AndNot,
                        b: ValueRef::Imm {
                            value: 0x1_0000,
                            bits: 64
                        },
                        ..
                    }
                )
            });
            assert!(rf_cleared, "{name} must clear RF on successful completion");
            assert!(
                !rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Intrinsic { .. } | SemanticAction::IntrinsicMulti { .. }
                )),
                "{name} must implement privilege control without an opaque intrinsic"
            );
        }
    }

    // ── The deferred-item programs: control effects, LL/SC, FP, Indexed, VLOOP ──

    use architectura_core::vm::{CondSrc, RegRef, RoundSrc, TargetSpec};
    use architectura_core::{AnnulRule, Cond, FpOp, RoundMode};

    fn run_prog(
        insn: &MockInsn,
        prog: &'static architectura_core::vm::SemProgram,
    ) -> (SemanticControl<ValueRef>, ActionRecorder) {
        let entry =
            SemEntry::sem("X", Pattern::Nop, OpKind::None, Default::default()).program(prog);
        record(insn, &entry)
    }

    #[test]
    fn ud2_is_an_unconditional_invalid_opcode_fault() {
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, rec) = run_prog(&insn, &UD2);
        assert!(rec.actions.is_empty(), "UD2 has no pre-fault state effects");
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Trap(trap)
                if trap.kind() == (FaultKind {
                    name: "#UD",
                    trigger: FaultTrigger::Undefined,
                    class: FaultClass::Fault,
                }) && trap.payload() == architectura_core::TrapPayload::None
        ));
        for mnemonic in ["UD0", "UD1", "UD2"] {
            let (alias_effect, alias_rec) =
                run_prog(&insn, program_for(mnemonic).expect("generated UD route"));
            assert!(
                alias_rec.actions.is_empty(),
                "{mnemonic} must not emit pre-fault state effects"
            );
            assert!(
                matches!(
                    alias_effect.edges().unwrap().successors()[0].destination(),
                    ControlDestination::Trap(trap)
                        if trap.kind() == (FaultKind {
                            name: "#UD",
                            trigger: FaultTrigger::Undefined,
                            class: FaultClass::Fault,
                        }) && trap.payload() == architectura_core::TrapPayload::None
                ),
                "{mnemonic} must terminate with #UD"
            );
        }
    }

    #[test]
    fn int3_is_an_unconditional_breakpoint_trap() {
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, rec) = run_prog(&insn, &INT3);
        assert!(rec.actions.is_empty(), "INT3 has no pre-trap state effects");
        let ControlDestination::Trap(trap) = effect.edges().unwrap().successors()[0].destination()
        else {
            panic!("INT3 must terminate in a trap")
        };
        assert_eq!(
            trap.kind(),
            FaultKind {
                name: "#BP",
                trigger: FaultTrigger::Breakpoint,
                class: FaultClass::Trap,
            }
        );
        let architectura_core::TrapPayload::Immediate(vector) = trap.payload() else {
            panic!("INT3 must retain its implicit vector")
        };
        assert_eq!(vector.role(), architectura_core::TrapImmediateRole::Vector);
        assert_eq!(vector.value(), 3);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            architectura_core::TrapImmediateSource::Implicit
        );
        assert!(program_for("INT3").is_some());
    }

    #[test]
    fn int_retains_its_encoded_imm8_vector_and_operand_source() {
        let insn = MockInsn {
            ops: vec![immediate(0x81, 8)],
            width: 8,
        };
        let (effect, rec) = run_prog(&insn, &INT);
        assert!(
            rec.actions.is_empty(),
            "INT has no modeled entry side effects"
        );
        let ControlDestination::Trap(trap) = effect.edges().unwrap().successors()[0].destination()
        else {
            panic!("INT must terminate in a trap")
        };
        assert_eq!(trap.kind(), SOFTWARE_INTERRUPT);
        let architectura_core::TrapPayload::Immediate(vector) = trap.payload() else {
            panic!("INT must retain its encoded vector")
        };
        assert_eq!(vector.role(), architectura_core::TrapImmediateRole::Vector);
        assert_eq!(vector.value(), 0x81);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            architectura_core::TrapImmediateSource::EncodedOperand(0)
        );
        assert!(program_for("INT").is_some());
    }

    #[test]
    fn into_is_a_conditional_overflow_trap_with_fallthrough() {
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, rec) = run_prog(&insn, &INTO);
        assert!(
            rec.actions.is_empty(),
            "INTO does not modify flags or state"
        );
        assert_eq!(effect.kind(), ControlTransferKind::ConditionalTrap);
        let [taken, fallthrough] = effect.edges().unwrap().successors() else {
            panic!("INTO must have trap and fallthrough successors")
        };
        let (ControlGuard::When(taken_condition), ControlGuard::Unless(fallthrough_condition)) =
            (taken.guard(), fallthrough.guard())
        else {
            panic!("INTO successors must use complementary guards")
        };
        assert_eq!(taken_condition, fallthrough_condition);
        assert_eq!(
            taken_condition,
            &ValueRef::Reg(regmap::flag(regmap::OF)),
            "INTO must be guarded by the architectural overflow flag"
        );
        let ControlDestination::Trap(trap) = taken.destination() else {
            panic!("INTO taken edge must trap")
        };
        assert_eq!(trap.kind(), OF);
        let architectura_core::TrapPayload::Immediate(vector) = trap.payload() else {
            panic!("INTO must retain its implicit vector")
        };
        assert_eq!(vector.value(), 4);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            architectura_core::TrapImmediateSource::Implicit
        );
        assert!(matches!(
            fallthrough.destination(),
            ControlDestination::Target(ControlTarget::NextInstruction)
        ));
        assert!(program_for("INTO").is_some());
    }

    #[test]
    fn vzero_instructions_have_explicit_narrow_vector_state_effects() {
        const LEGACY_AVX_VECTOR_REGS: usize = 16;
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };

        let vzeroupper = program_for("VZEROUPPER").expect("VZEROUPPER is generated");
        let (effect, upper) = run_prog(&insn, vzeroupper);
        assert_eq!(effect.kind(), ControlTransferKind::Fallthrough);
        let upper_writes: Vec<_> = upper
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, value, .. }
                    if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&reg.id.cid) =>
                {
                    Some((reg.id.cid, reg.id.offset, reg.bits, value))
                }
                _ => None,
            })
            .collect();
        assert_eq!(upper_writes.len(), LEGACY_AVX_VECTOR_REGS);
        assert!(upper_writes.iter().all(|(_, offset, bits, value)| {
            *offset == 128
                && *bits == 384
                && matches!(
                    value,
                    ValueRef::Imm {
                        value: 0,
                        bits: 384
                    }
                )
        }));
        assert_eq!(
            upper_writes.first().map(|(cid, ..)| *cid),
            Some(regmap::VEC_BASE)
        );
        assert_eq!(
            upper_writes.last().map(|(cid, ..)| *cid),
            Some(regmap::VEC_BASE + LEGACY_AVX_VECTOR_REGS as u32 - 1)
        );

        let vzeroall = program_for("VZEROALL").expect("VZEROALL is generated");
        let (effect, all) = run_prog(&insn, vzeroall);
        assert_eq!(effect.kind(), ControlTransferKind::Fallthrough);
        let all_writes: Vec<_> = all
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::WriteReg { reg, value, .. }
                    if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&reg.id.cid) =>
                {
                    Some((reg.id.cid, reg.bits, value))
                }
                _ => None,
            })
            .collect();
        assert_eq!(all_writes.len(), LEGACY_AVX_VECTOR_REGS);
        assert!(all_writes.iter().all(|(_, bits, value)| {
            *bits == 512
                && matches!(
                    value,
                    ValueRef::Imm {
                        value: 0,
                        bits: 512
                    }
                )
        }));
        assert!(std::ptr::eq(program_for("VZEROUPPER").unwrap(), vzeroupper));
        assert!(std::ptr::eq(program_for("VZEROALL").unwrap(), vzeroall));
    }

    /// A PC-relative `JMP`: `Jump(Direct(NextAddr + 0x20))` → a direct target VA.
    #[test]
    fn jump_resolves_pc_relative_target() {
        static JMP: SemProgram = SemProgram::new(
            0,
            &[Return(EffectSpec::Jump(TargetSpec::Direct(Add(
                &NextAddr,
                &Lit(0x20),
            ))))],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, _) = run_prog(&insn, &JMP);
        assert_eq!(effect.kind(), ControlTransferKind::Jump);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(ControlTarget::Direct(va))
                if *va == 0x1003 + 0x20
        ));
    }

    /// A conditional branch with MIPS-style delay-slot metadata.
    #[test]
    fn branch_carries_delay_slot_metadata() {
        static BR: SemProgram = SemProgram::new(
            1,
            &[
                EvalCond {
                    dst: 0,
                    cond: CondSrc::Lit(Cond::Eq),
                },
                Return(EffectSpec::Branch {
                    cond: 0,
                    taken: TargetSpec::Direct(Lit(0x2000)),
                    delay_slots: 1,
                    annul: AnnulRule::AnnulIfNotTaken,
                }),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, _) = run_prog(&insn, &BR);
        assert_eq!(effect.kind(), ControlTransferKind::Branch);
        let successors = effect.edges().unwrap().successors();
        assert!(matches!(
            successors[1].destination(),
            ControlDestination::Target(ControlTarget::Direct(0x1003))
        ));
        assert!(matches!(
            successors[0].schedule(),
            ControlSchedule::AfterDelaySlots {
                count,
                disposition: DelaySlotDisposition::Execute,
                ..
            } if count.get() == 1
        ));
        assert!(matches!(
            successors[1].schedule(),
            ControlSchedule::AfterDelaySlots {
                count,
                disposition: DelaySlotDisposition::Annul,
                ..
            } if count.get() == 1
        ));
    }

    /// `RET` with a stack-popped return address → `Return { target: None }`.
    #[test]
    fn ret_returns_control_effect() {
        static RET: SemProgram = SemProgram::new(0, &[Return(EffectSpec::Ret(None))]);
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, _) = run_prog(&insn, &RET);
        assert_eq!(effect.kind(), ControlTransferKind::Return);
        assert!(matches!(
            effect.edges().unwrap().successors()[0].destination(),
            ControlDestination::Incomplete(_)
        ));
    }

    /// `REP` returns a driver-instantiated loop carrying its body program.
    #[test]
    fn rep_returns_loop_with_body() {
        static BODY: SemProgram = SemProgram::new(0, &[Return(EffectSpec::FallThrough)]);
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(0),
                    w: Lit(1),
                },
                Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );
        static REP: SemProgram = SemProgram::new(
            2,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RCX)),
                    w: Lit(64),
                },
                Const {
                    dst: 1,
                    val: Lit(0),
                    w: Lit(64),
                },
                Cmp {
                    dst: 0,
                    op: CmpOp::Ne,
                    a: 0,
                    b: 1,
                },
                Return(EffectSpec::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (effect, _) = run_prog(&insn, &REP);
        assert_eq!(
            effect.kind(),
            ControlTransferKind::Repeat,
            "REP lifts to a loop shape"
        );
    }

    /// `LDXR`/`STXR`: load-linked then store-conditional (the reservation monitor).
    #[test]
    fn ll_sc_records_exclusive_ops() {
        static LLSC: SemProgram = SemProgram::new(
            4,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RAX)),
                    w: Lit(64),
                }, // address
                LoadExcl {
                    dst: 1,
                    addr: 0,
                    w: Lit(64),
                    event: AtomicEventSpec::new(
                        0,
                        MemoryOrderingSource::Explicit(MemoryOrdering::Relaxed),
                        AtomicAccess::single(
                            AtomicUnit::Access,
                            AtomicScope::System,
                            AtomicDomain::FullSystem,
                        ),
                        ReservationAction::Establish(ReservationId(7)),
                    ),
                },
                StoreExcl {
                    dst: 2,
                    addr: 0,
                    src: 1,
                    w: Lit(64),
                    event: AtomicEventSpec::new(
                        0,
                        MemoryOrderingSource::Explicit(MemoryOrdering::Relaxed),
                        AtomicAccess::single(
                            AtomicUnit::Access,
                            AtomicScope::System,
                            AtomicDomain::FullSystem,
                        ),
                        ReservationAction::TestAndClear(ReservationId(7)),
                    ),
                },
                Zext {
                    dst: 3,
                    a: 2,
                    w: Lit(64),
                },
                WriteReg {
                    reg: RegRef::Named(id(regmap::RBX)),
                    src: 3,
                    w: Lit(64),
                }, // success flag
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                64,
            ))],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &LLSC);
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::LoadExcl { .. })));
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::StoreExcl { .. })));
    }

    /// FP add with static round-toward-zero + a status output → a rounding-tagged
    /// multi-output op.
    #[test]
    fn fp_rounding_and_status_are_captured() {
        static FADD: SemProgram = SemProgram::new(
            4,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RAX)),
                    w: Lit(64),
                },
                ReadReg {
                    dst: 1,
                    reg: RegRef::Named(id(regmap::RBX)),
                    w: Lit(64),
                },
                FpBinOpEx {
                    dst: 2,
                    status: Some(3),
                    op: FpOp::Add,
                    a: 0,
                    b: 1,
                    w: Lit(64),
                    round: RoundSrc::Static(RoundMode::Zero),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &FADD);
        let name = rec.actions.iter().find_map(|a| match a {
            SemanticAction::IntrinsicMulti { dsts, .. } => Some((
                a.intrinsic_name().expect("intrinsic name").to_string(),
                dsts.len(),
            )),
            _ => None,
        });
        assert_eq!(
            name,
            Some(("fp.add.rtz".to_string(), 2)),
            "value + status, round-tagged"
        );
    }

    /// x87-style indexed register: a gather read and a scatter write over a bank.
    #[test]
    fn indexed_register_gather_and_scatter() {
        const FPR: RegisterId = RegisterId::physical(0x200, regmap::ARCH);
        static X87: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: Lit(3),
                    w: Lit(8),
                }, // ST index
                ReadReg {
                    dst: 1,
                    reg: RegRef::Indexed {
                        base: FPR,
                        index: 0,
                        count: 8,
                        index_bits: 8,
                    },
                    w: Lit(80),
                },
                WriteReg {
                    reg: RegRef::Indexed {
                        base: FPR,
                        index: 0,
                        count: 8,
                        index_bits: 8,
                    },
                    src: 1,
                    w: Lit(80),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &X87);
        let read_bank = rec.actions.iter().find_map(|action| match action {
            SemanticAction::IndexedRegisterRead { bank, index } => Some((*bank, index)),
            _ => None,
        });
        let write_bank = rec.actions.iter().find_map(|action| match action {
            SemanticAction::IndexedRegisterWrite { bank, index, value } => {
                Some((*bank, index, value))
            }
            _ => None,
        });
        let (read_bank, read_index) = read_bank.expect("gather retains its bank marker");
        assert_eq!(read_bank.base(), FPR);
        assert_eq!(read_bank.count(), 8);
        assert_eq!(read_bank.index_bits(), 8);
        assert_eq!(read_bank.element_bits(), 80);
        assert!(matches!(read_index, ValueRef::Imm { value: 3, bits: 8 }));
        let (write_bank, write_index, _) = write_bank.expect("scatter retains its bank marker");
        assert_eq!(write_bank, read_bank);
        assert_eq!(write_index, read_index);
        // Gather: 8 selects; scatter: 8 selects + 8 writes.
        let selects = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::Select { .. }))
            .count();
        let writes = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::WriteReg { .. }))
            .count();
        assert_eq!(selects, 16, "8 gather + 8 scatter selects");
        assert_eq!(
            writes, 8,
            "scatter writes each bank register under a predicate"
        );
    }

    /// VLOOP: an emit-time unroll to VLmax with a runtime `lane < vl` predicate.
    #[test]
    fn vloop_emits_masked_lanes() {
        static VADD: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: Lit(3),
                    w: Lit(32),
                }, // runtime VL = 3
                VLoop {
                    count: 0,
                    count_bits: 32,
                    max: Lit(4),
                    active: 1,
                    body: &[Const {
                        dst: 2,
                        val: Lane,
                        w: Lit(32),
                    }],
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &VADD);
        // One ULt active-lane predicate per lane, up to VLmax = 4.
        let ults = rec
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::Compare {
                        op: architectura_core::CmpOp::ULt,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            ults, 4,
            "the runtime active-lane predicate is emitted per lane"
        );
    }

    // ── Newly-added capability gaps: vector, FP unary/convert/compare, fence,
    //    atomic cmpxchg, and the Switch terminator. ──

    /// A packed extract lowers through the emitter's vector path.
    #[test]
    fn vector_extract_and_binop() {
        static V: SemProgram = SemProgram::new(
            4,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RAX)),
                    w: Lit(128),
                },
                ReadReg {
                    dst: 1,
                    reg: RegRef::Named(id(regmap::RBX)),
                    w: Lit(128),
                },
                VecBinOp {
                    dst: 2,
                    op: BinOp::Add,
                    a: 0,
                    b: 1,
                    elem_bits: Lit(32),
                    lanes: Lit(4),
                },
                VExtract {
                    dst: 3,
                    vec: 2,
                    lane: Lit(1),
                    elem_bits: Lit(32),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 128,
        };
        let (_, rec) = run_prog(&insn, &V);
        // The default vec_binop lowers per-lane (extract/binop/insert); a lane
        // extract appears as a named vector intrinsic.
        assert!(rec
            .actions
            .iter()
            .any(|a| intrinsic_named(a, "vec.extract")));
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. })));
    }

    /// FP unary + compare lower to their named FP ops (round-tag preserved).
    #[test]
    fn fp_unary_and_compare() {
        static F: SemProgram = SemProgram::new(
            3,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RAX)),
                    w: Lit(64),
                },
                FpUnary {
                    dst: 1,
                    op: architectura_core::FpUnOp::Sqrt,
                    a: 0,
                    w: Lit(64),
                },
                FpCompare {
                    dst: 2,
                    status: None,
                    pred: architectura_core::FpCmp::Oeq,
                    a: 0,
                    b: 1,
                    w: Lit(64),
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &F);
        assert!(rec.actions.iter().any(|a| intrinsic_named(a, "fp.sqrt")));
        assert!(rec.actions.iter().any(|a| intrinsic_named(a, "fp.cmp.oeq")));
    }

    /// Fence classes and compare-exchange failure ordering survive the complete
    /// SemProgram → VM → recorder path without collapsing to a target ordering.
    #[test]
    fn fence_and_cmpxchg() {
        let none = MockInsn {
            ops: vec![],
            width: 64,
        };
        for (name, expected) in [
            (
                "LFENCE",
                FenceRequest::new(
                    FenceKind::Combined,
                    MemoryOrdering::Acquire,
                    FenceScope::System,
                    FenceDomain::FullSystem,
                    FenceAccess::Reads,
                    FenceCompletion::CompleteAccesses,
                ),
            ),
            (
                "SFENCE",
                FenceRequest::new(
                    FenceKind::Memory,
                    MemoryOrdering::Release,
                    FenceScope::System,
                    FenceDomain::FullSystem,
                    FenceAccess::Writes,
                    FenceCompletion::CompleteAccesses,
                ),
            ),
            (
                "MFENCE",
                FenceRequest::new(
                    FenceKind::Memory,
                    MemoryOrdering::SequentiallyConsistent,
                    FenceScope::System,
                    FenceDomain::FullSystem,
                    FenceAccess::ReadsAndWrites,
                    FenceCompletion::CompleteAccesses,
                ),
            ),
        ] {
            let program = program_for(name).expect("fence must resolve through generated dispatch");
            let (_, rec) = run_prog(&none, program);
            assert!(
                rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::Fence { request } if *request == expected
                )),
                "{name} retains its exact guest fence request"
            );
        }

        static C: SemProgram = SemProgram::new(
            5,
            &[
                ReadReg {
                    dst: 0,
                    reg: RegRef::Named(id(regmap::RAX)),
                    w: Lit(64),
                }, // addr
                ReadReg {
                    dst: 1,
                    reg: RegRef::Named(id(regmap::RCX)),
                    w: Lit(64),
                }, // expected
                ReadReg {
                    dst: 2,
                    reg: RegRef::Named(id(regmap::RDX)),
                    w: Lit(64),
                }, // desired
                Fence {
                    request: x86_fence(
                        FenceKind::Memory,
                        MemoryOrdering::SequentiallyConsistent,
                        FenceAccess::ReadsAndWrites,
                    ),
                },
                AtomicCmpxchg {
                    old: 3,
                    ok: 4,
                    addr: 0,
                    expected: 1,
                    desired: 2,
                    w: Lit(64),
                    event: x86_atomic_event(0),
                    failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                        CompareExchangeFailureOrdering::SameAsEvent,
                    ),
                    writeback_on_failure: true,
                },
                Return(EffectSpec::FallThrough),
            ],
        );
        let insn = MockInsn {
            ops: vec![OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                64,
            ))],
            width: 64,
        };
        let (_, rec) = run_prog(&insn, &C);
        assert!(rec
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Fence { .. })));
        let event = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::AtomicCmpxchg { event, .. } => Some(event),
                _ => None,
            })
            .expect("compare-exchange is recorded");
        assert_eq!(
            event.request().ordering,
            MemoryOrdering::SequentiallyConsistent
        );
        assert_eq!(
            event.request().atomicity,
            architectura_core::Atomicity::Atomic(AtomicAccess::single(
                AtomicUnit::Access,
                AtomicScope::System,
                AtomicDomain::FullSystem,
            ))
        );
        assert_eq!(
            event.descriptor().compare_exchange_failure_ordering,
            CompareExchangeFailureOrdering::SameAsEvent
        );
    }

    /// A jump table returns a `Switch` with resolved case/default target VAs.
    #[test]
    fn switch_resolves_jump_table() {
        static S: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: Lit(5),
                    w: Lit(32),
                },
                Return(EffectSpec::Switch {
                    value: 0,
                    cases: &[
                        ControlCaseSpecRef::u64(1, 32, Lit(0x100)),
                        ControlCaseSpecRef::u64(5, 32, Lit(0x500)),
                    ],
                    default: Lit(0x999),
                }),
            ],
        );
        let insn = MockInsn {
            ops: vec![],
            width: 32,
        };
        let (effect, _) = run_prog(&insn, &S);
        assert_eq!(effect.kind(), ControlTransferKind::Switch);
        let successors = effect.edges().unwrap().successors();
        assert_eq!(successors.len(), 3);
        for (successor, expected_case, expected_target) in
            [(&successors[0], 1, 0x100), (&successors[1], 5, 0x500)]
        {
            assert!(matches!(
                successor.guard(),
                ControlGuard::SelectorEquals { value, .. }
                    if value.bits() == 32 && value.limbs() == [expected_case]
            ));
            assert!(matches!(
                successor.destination(),
                ControlDestination::Target(ControlTarget::Direct(target))
                    if *target == expected_target
            ));
        }
        assert!(matches!(
            successors[2].guard(),
            ControlGuard::SelectorDefault { .. }
        ));
        assert!(matches!(
            successors[2].destination(),
            ControlDestination::Target(ControlTarget::Direct(0x999))
        ));
    }

    // ── Retired native handlers: the action stream each ported program emits,
    //    pinned to what the deleted Rust L3 handler emitted for the same
    //    decoded form (byte-identical; SAHF only up to its flag commit order,
    //    which the `flags` block normalizes). ──

    fn record_with<F: FnOnce(&mut LiftCtx<ActionRecorder>)>(f: F) -> ActionRecorder {
        let mut rec = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        {
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            f(&mut ctx);
        }
        rec
    }

    fn xmm(n: u32) -> OperandView {
        OperandView::Register(RegisterDesc::physical(
            regmap::VEC_BASE + n,
            regmap::ARCH,
            128,
        ))
    }

    /// The SSE frontier: packed integer ops lower to per-lane `VecBinOp`; a whole
    /// register op to one `BinOp`; packed FP unrolls through `FpBinOp`. These had
    /// no prior handler (opaque stubs), so we assert the faithful structure.
    #[test]
    fn sse_packed_ops_lower_to_vector_ops() {
        let insn = MockInsn {
            ops: vec![xmm(0), xmm(1)],
            width: 128,
        };

        // PADDB: the default vec_binop lowers to 16 per-lane adds + lane gathers.
        let entry = SemEntry::sem("PADDB", Pattern::Native, OpKind::None, Default::default());
        let rec = record_with(|ctx| {
            crate::x86::lift(ctx, &insn, &entry).expect("valid test semantics");
        });
        let adds = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. }))
            .count();
        assert_eq!(adds, 16, "PADDB adds 16 byte lanes");
        assert!(rec
            .actions
            .iter()
            .any(|a| intrinsic_named(a, "vec.extract")));
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE)
        ));

        // PMULLW/PMULLD: packed multiply-low lane counts.
        let e = SemEntry::sem("PMULLW", Pattern::Native, OpKind::None, Default::default());
        let rec = record_with(|ctx| {
            crate::x86::lift(ctx, &insn, &e).expect("valid test semantics");
        });
        let muls = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Mul, .. }))
            .count();
        assert_eq!(muls, 8, "PMULLW multiplies 8 word lanes");
        let e = SemEntry::sem("PMULLD", Pattern::Native, OpKind::None, Default::default());
        let rec = record_with(|ctx| {
            crate::x86::lift(ctx, &insn, &e).expect("valid test semantics");
        });
        let muls = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Mul, .. }))
            .count();
        assert_eq!(muls, 4, "PMULLD multiplies 4 dword lanes");

        // PXOR: a single whole-register XOR.
        let e = SemEntry::sem("PXOR", Pattern::Native, OpKind::None, Default::default());
        let rec = record_with(|ctx| {
            crate::x86::lift(ctx, &insn, &e).expect("valid test semantics");
        });
        let xors = rec
            .actions
            .iter()
            .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Xor, .. }))
            .count();
        assert_eq!(xors, 1, "PXOR is one 128-bit XOR, not per-lane");

        // ADDPS: 4 packed FP adds.
        let rec = record_non_admitted_program(&insn, "ADDPS");
        let fadds = rec
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    SemanticAction::FpBinOp {
                        op: architectura_core::FpOp::Add,
                        ..
                    }
                ) || intrinsic_name_starts_with(a, "fp.add")
            })
            .count();
        // `ADDPS` binds the IEEE status so it can accumulate MXCSR's sticky
        // flags, and a status consumer is what makes the per-lane op the
        // status-bearing `fp.add` intrinsic rather than a bare
        // `SemanticAction::FpBinOp`. Both spell the same operation; what is
        // pinned is that there are four of them, one per f32 lane.
        assert_eq!(fadds, 4, "ADDPS adds 4 f32 lanes");
    }

    /// The SSE/SSE2 expansion: one representative per lowering family.
    #[test]
    fn sse_expansion_families() {
        let insn = MockInsn {
            ops: vec![xmm(0), xmm(1)],
            width: 128,
        };
        let run = |m: &'static str| record_non_admitted_program(&insn, m);
        let count = |r: &ActionRecorder, f: fn(&SemanticAction) -> bool| {
            r.actions.iter().filter(|a| f(a)).count()
        };

        // VecBinOp arith: PADDW → 8 word adds; PADDSB → saturating.
        assert_eq!(
            count(&run("PADDW"), |a| matches!(
                a,
                SemanticAction::BinOp { op: BinOp::Add, .. }
            )),
            8
        );
        assert!(run("PADDSB").actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::AddSatS,
                ..
            }
        )));
        // Whole-register: PAND → one And; PANDN → AndNot (operands swapped).
        assert_eq!(
            count(&run("PAND"), |a| matches!(
                a,
                SemanticAction::BinOp { op: BinOp::And, .. }
            )),
            1
        );
        assert!(run("PANDN").actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::AndNot,
                ..
            }
        )));
        // Packed FP: ADDPD → 2 f64 adds. Either spelling — see `ADDPS` above for
        // why binding the IEEE status changes which one the interpreter emits.
        assert_eq!(
            count(&run("ADDPD"), |a| intrinsic_name_starts_with(a, "fp.add")
                || matches!(
                    a,
                    SemanticAction::FpBinOp {
                        op: architectura_core::FpOp::Add,
                        ..
                    }
                )),
            2
        );
        // Min/max is one packed `VecBinOp`. The default emitter still expands
        // it per lane, so the recorder sees 16 `UMin` binops and no selects --
        // where it used to see a cmp+select pair per lane.
        assert_eq!(
            count(&run("PMINUB"), |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::UMin,
                    ..
                }
            )),
            16
        );
        assert_eq!(
            count(&run("PMINUB"), |a| matches!(
                a,
                SemanticAction::Select { .. }
            )),
            0
        );
        // Compare mask: PCMPEQB → 16 lane compares.
        assert_eq!(
            count(&run("PCMPEQB"), |a| matches!(
                a,
                SemanticAction::Compare {
                    op: architectura_core::CmpOp::Eq,
                    ..
                }
            )),
            16
        );
        // Absolute value is max(x, -x) as two packed ops -- a `VecUnOp` neg
        // and a `VecBinOp` smax -- rather than a per-lane cmp+select.
        assert_eq!(
            count(&run("PABSB"), |a| matches!(
                a,
                SemanticAction::UnOp {
                    op: architectura_core::UnOp::Neg,
                    ..
                }
            )),
            16
        );
        assert_eq!(
            count(&run("PABSB"), |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::SMax,
                    ..
                }
            )),
            16
        );
        assert_eq!(
            count(&run("PABSB"), |a| matches!(
                a,
                SemanticAction::Select { .. }
            )),
            0
        );
    }

    /// The SSE deferred set: widening muls, average, SAD, scalar SS/SD, shifts.
    #[test]
    fn sse_deferred_families() {
        let vv = MockInsn {
            ops: vec![xmm(0), xmm(1)],
            width: 128,
        };
        let run = |insn: &MockInsn, m: &'static str| record_non_admitted_program(insn, m);
        let count = |r: &ActionRecorder, f: fn(&SemanticAction) -> bool| {
            r.actions.iter().filter(|a| f(a)).count()
        };

        assert_eq!(
            count(&run(&vv, "PMULHW"), |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideS,
                    ..
                }
            )),
            8
        );
        assert_eq!(
            count(&run(&vv, "PMULHUW"), |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideU,
                    ..
                }
            )),
            8
        );
        assert_eq!(
            count(&run(&vv, "PMULUDQ"), |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideU,
                    ..
                }
            )),
            2
        );
        assert!(run(&vv, "PAVGB").actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::LShr,
                ..
            }
        )));
        // The 3DNow! rows are MMX-register instructions (`mmx.asem`): their
        // operands are MM registers, which the program rebases onto the x87
        // stack; an XMM operand is outside that bank.
        let mm = |n: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::MMX_BASE + n,
                regmap::ARCH,
                64,
            ))
        };
        let mm_mm = MockInsn {
            ops: vec![mm(0), mm(1)],
            width: 64,
        };
        let pmulhrw = run(&mm_mm, "PMULHRW");
        assert_eq!(
            count(&pmulhrw, |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::Mul,
                    bits: 32,
                    ..
                }
            )),
            4,
            "PMULHRW multiplies four signed 16-bit lanes after widening"
        );
        assert_eq!(
            count(&pmulhrw, |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::AShr,
                    bits: 32,
                    ..
                }
            )),
            4,
            "PMULHRW rounds and arithmetic-shifts each widened lane"
        );
        // Each byte lane is widened by one bit (`(x + y + 1) >> 1` cannot
        // overflow 9 bits) before the logical shift.
        let pavgusb = run(&mm_mm, "PAVGUSB");
        assert_eq!(
            count(&pavgusb, |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::LShr,
                    bits: 9,
                    ..
                }
            )),
            8,
            "PAVGUSB logically shifts each widened byte lane"
        );
        let psadbw = run(&vv, "PSADBW");
        assert_eq!(
            count(&psadbw, |a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::SubSatU,
                    ..
                }
            )),
            32,
            "two saturating differences form each of 16 absolute differences"
        );
        assert_eq!(
            count(&psadbw, |a| intrinsic_named(a, "sse.psadbw")),
            0,
            "PSADBW is compositional rather than opaque"
        );
        // Scalar: lane-0 op only.
        //
        // `ADDSS` binds the IEEE status output so it can accumulate MXCSR's
        // sticky exception flags, and a status consumer is exactly what makes
        // the interpreter lower `FpBinOpEx` to the status-bearing `fp.add`
        // intrinsic pair instead of a bare `SemanticAction::FpBinOp`. Both
        // spell the same operation, so the count accepts either — what is being
        // pinned here is that there is exactly *one* of them, the lane-0 op.
        assert_eq!(
            count(&run(&vv, "ADDSS"), |a| matches!(
                a,
                SemanticAction::FpBinOp {
                    op: architectura_core::FpOp::Add,
                    ..
                }
            ) || intrinsic_name_starts_with(
                a, "fp.add"
            )),
            1
        );
        // Per-lane shift guarded by a count<width select.
        let psll = run(&vv, "PSLLW");
        assert!(psll
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Shl, .. })));
        assert!(psll
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Select { .. })));
        // Whole-register byte shift by an immediate.
        let dq = MockInsn {
            ops: vec![xmm(0), immop(4, 8)],
            width: 128,
        };
        assert!(run(&dq, "PSLLDQ").actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::Shl,
                bits: 128,
                ..
            }
        )));
    }

    fn ymm(n: u32) -> OperandView {
        OperandView::Register(RegisterDesc::physical(
            regmap::VEC_BASE + n,
            regmap::ARCH,
            256,
        ))
    }

    /// AVX 3-operand ops are width-generic: the *same* `VPADDW` program does 16
    /// word lanes for `ymm` (256-bit) and 8 for `xmm` (128-bit).
    #[test]
    fn avx_width_generic() {
        let run = |insn: &MockInsn, m: &'static str| {
            let e = SemEntry::sem(m, Pattern::Native, OpKind::None, Default::default());
            record_with(|ctx| {
                crate::x86::lift(ctx, insn, &e).expect("valid test semantics");
            })
        };
        let adds = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Add, .. }))
                .count()
        };

        let y = MockInsn {
            ops: vec![ymm(0), ymm(1), ymm(2)],
            width: 256,
        };
        assert_eq!(adds(&run(&y, "VPADDW")), 16, "VPADDW ymm → 16 word lanes");
        let x = MockInsn {
            ops: vec![xmm(0), xmm(1), xmm(2)],
            width: 128,
        };
        assert_eq!(
            adds(&run(&x, "VPADDW")),
            8,
            "VPADDW xmm → 8 word lanes (same program)"
        );
        // 3-operand VPANDN → AndNot (~src1 & src2).
        assert!(run(&y, "VPANDN").actions.iter().any(|a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::AndNot,
                ..
            }
        )));
    }

    /// The gap finishers: BMI, vector move/convert/shuffle, MULX, COMISS, atomics.
    #[test]
    fn gap_finisher_families() {
        let run = |ops: Vec<OperandView>, w: u16, m: &'static str| {
            let insn = MockInsn { ops, width: w };
            record_non_admitted_program(&insn, m)
        };
        let has = |r: &ActionRecorder, f: fn(&SemanticAction) -> bool| r.actions.iter().any(f);
        let g3 = || {
            vec![
                reg(regmap::RAX, 64),
                reg(regmap::RBX, 64),
                reg(regmap::RCX, 64),
            ]
        };
        let g2 = || vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)];

        assert!(has(
            &run(vec![xmm(0), xmm(1)], 128, "MOVAPS"),
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE)
        ));
        assert!(has(&run(g3(), 64, "ANDN"), |a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::AndNot,
                ..
            }
        )));
        assert!(has(&run(g2(), 64, "BLSI"), |a| matches!(
            a,
            SemanticAction::UnOp {
                op: architectura_core::UnOp::Neg,
                ..
            }
        )));
        assert!(has(&run(g2(), 64, "BSF"), |a| matches!(
            a,
            SemanticAction::UnOp {
                op: architectura_core::UnOp::Ctz,
                ..
            }
        )));
        assert!(has(&run(g3(), 64, "MULX"), |a| matches!(
            a,
            SemanticAction::BinOp {
                op: BinOp::MulWideU,
                ..
            }
        )));
        assert_eq!(
            run(vec![xmm(0), xmm(1)], 128, "CVTPS2DQ")
                .actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.to_sint"))
                .count(),
            4
        );
        assert!(has(
            &run(vec![xmm(0), xmm(1), immop(0x1B, 8)], 128, "PSHUFD"),
            |a| intrinsic_named(a, "vec.extract")
        ));
        assert!(has(&run(vec![xmm(0), xmm(1)], 128, "COMISS"), |a| {
            intrinsic_named(a, "fp.cmp.ueq")
        }));
        let atomic_mem = OperandView::Memory(architectura_core::MemoryView::base(
            RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
            64,
        ));
        let atomic_insn = MockInsn {
            ops: vec![atomic_mem, reg(regmap::RBX, 64)],
            width: 64,
        };
        // RAO-INT resolves through the ordinary dispatcher: it is
        // unconditionally atomic rather than LOCK-gated, so `atomic_program_for`
        // (which lifting consults only for an explicit LOCK prefix) is not where
        // it lives. The `AtomicRmw` action asserted below is what carries its
        // indivisibility, and it comes from the ordinary program.
        let atomic_entry = SemEntry::sem("AADD", Pattern::Nop, OpKind::None, Default::default())
            .program(program_for("AADD").expect("generated AADD route"));
        let atomic_record = record(&atomic_insn, &atomic_entry).1;
        assert!(has(&atomic_record, |a| matches!(
            a,
            SemanticAction::AtomicRmw {
                op: architectura_core::AtomicOp::Add,
                ..
            }
        )));
        // ENTER takes both of its immediates: imm16 is the frame size and imm8
        // is the nesting level that drives the display copies.
        assert!(has(
            &run(vec![immop(16, 16), immop(0, 8)], 64, "ENTER"),
            |a| matches!(a, SemanticAction::Store { .. })
        ));
    }

    /// The final holdouts: TBM bit-ops, FINIT, PUSHFQ/POPFQ, FCOM/FCMOVB, FMA.
    #[test]
    fn final_holdouts() {
        let run = |ops: Vec<OperandView>, w: u16, m: &'static str| {
            let insn = MockInsn { ops, width: w };
            record_non_admitted_program(&insn, m)
        };
        let has = |r: &ActionRecorder, f: fn(&SemanticAction) -> bool| r.actions.iter().any(f);
        let none = || vec![];

        // TBM: BLCFILL = src & (src+1).
        let g2 = vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64)];
        assert!(has(&run(g2, 64, "BLCFILL"), |a| matches!(
            a,
            SemanticAction::BinOp { op: BinOp::And, .. }
        )));
        // PUSHFQ assembles flags (Or) and stores; POPFQ loads and writes ZF.
        let push = run(none(), 64, "PUSHFQ");
        assert!(has(&push, |a| matches!(a, SemanticAction::Store { .. })));
        assert!(has(&push, |a| matches!(
            a,
            SemanticAction::BinOp { op: BinOp::Or, .. }
        )));
        let pop = run(none(), 64, "POPFQ");
        assert!(has(&pop, |a| matches!(a, SemanticAction::Load { .. })));
        assert!(has(
            &pop,
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::ZF)
        ));
        // FMA: per-lane fused multiply-add.
        let y = vec![ymm(0), ymm(1), ymm(2)];
        assert_eq!(
            run(y, 256, "VFMADD213PS")
                .actions
                .iter()
                .filter(|a| intrinsic_named(a, "fp.fma"))
                .count(),
            8
        );
    }

    /// The string frontier: `MOVS`/`STOS`/`LODS` load/store through RSI/RDI and
    /// advance the pointer(s) by a DF-selected delta.
    #[test]
    fn string_ops_load_store_and_advance_pointers() {
        let run = |m: &'static str| {
            let insn = MockInsn {
                ops: string_ops(m, 32),
                width: 32,
            }; // 4-byte element
            let e = SemEntry::sem(m, Pattern::Native, OpKind::None, Default::default());
            record_with(|ctx| {
                crate::x86::lift(ctx, &insn, &e).expect("valid test semantics");
            })
        };
        let wrote = |rec: &ActionRecorder, cid: u32| {
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
        };

        let movs = run("MOVS");
        assert!(movs
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Load { .. })));
        assert!(movs
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Store { .. })));
        assert!(
            movs.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Select { .. })),
            "DF selects the delta"
        );
        assert!(
            wrote(&movs, regmap::RSI) && wrote(&movs, regmap::RDI),
            "both pointers advance"
        );

        let stos = run("STOS");
        assert!(stos
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Store { .. })));
        assert!(wrote(&stos, regmap::RDI));

        let lods = run("LODS");
        assert!(lods
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Load { .. })));
        assert!(wrote(&lods, regmap::RAX) && wrote(&lods, regmap::RSI));
    }

    /// A `REP`-prefixed string op lifts to a `ControlEffect::Rep` loop (the body
    /// program carried for the driver), not a single element.
    #[test]
    fn rep_prefixed_string_op_lifts_a_loop() {
        struct RepMock {
            width: u16,
            prefix: architectura_core::RepPrefix,
            ops: Vec<OperandView>,
        }
        impl InsnView for RepMock {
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
                2
            }
            fn address(&self) -> u64 {
                0x1000
            }
            fn next_address(&self) -> u64 {
                0x1002
            }
            fn rep_prefix(&self) -> Option<architectura_core::RepPrefix> {
                Some(self.prefix)
            }
        }

        for m in ["MOVS", "STOS", "LODS", "SCAS", "CMPS"] {
            let insn = RepMock {
                width: 32,
                prefix: architectura_core::RepPrefix::Rep,
                ops: string_ops(m, 32),
            };
            let entry = SemEntry::sem(m, Pattern::Native, OpKind::None, Default::default());
            let effect = {
                let mut rec = ActionRecorder::new();
                let profile = profile_of(LONG64).unwrap();
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile,
                    insn_va: 0x1000,
                    next_va: 0x1002,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                crate::x86::lift(&mut ctx, &insn, &entry).expect("valid REP semantics")
            };
            assert_eq!(
                effect.kind(),
                ControlTransferKind::Repeat,
                "REP {m} lifts to a driver loop"
            );

            // MOVS/STOS/LODS iterate in the body. REPE/REPNE SCAS/CMPS run the
            // whole iteration in the latch (empty body) so that their status
            // flags become visible only on the iteration that ends the
            // instruction; their latch is the iteration program here.
            let (body, carried_entry) = {
                let repeat = effect.repeat().expect("REP control carries a body");
                let parts = repeat.body();
                let iteration = if matches!(m, "SCAS" | "CMPS") {
                    parts.latch
                } else {
                    parts.body
                };
                (iteration, parts.entry)
            };
            let mut body_rec = ActionRecorder::new();
            let profile = profile_of(LONG64).unwrap();
            let mut state = NoState;
            let mut ctx = LiftCtx {
                emitter: &mut body_rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1002,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura_core::run_program(body, &mut ctx, &insn, &carried_entry)
                .expect("valid REP iteration");

            let memory_positions: Vec<_> = body_rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| {
                    matches!(
                        action,
                        SemanticAction::Load { .. }
                            | SemanticAction::LoadCond { .. }
                            | SemanticAction::Store { .. }
                    )
                    .then_some(position)
                })
                .collect();
            let write_positions: Vec<_> = body_rec
                .actions
                .iter()
                .enumerate()
                .filter_map(|(position, action)| {
                    matches!(action, SemanticAction::WriteReg { .. }).then_some(position)
                })
                .collect();
            assert!(!memory_positions.is_empty(), "REP {m} has a memory event");
            assert!(!write_positions.is_empty(), "REP {m} updates restart state");
            assert!(
                write_positions
                    .iter()
                    .all(|position| *position > *memory_positions.last().unwrap()),
                "REP {m}: a faulting element access must precede flags, pointers, and RCX updates"
            );
            assert_eq!(
                body_rec
                    .actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id == id(regmap::RCX)))
                    .count(),
                1,
                "REP {m} decrements RCX exactly once per completed iteration"
            );
            assert!(
                body_rec
                    .actions
                    .iter()
                    .all(|action| !matches!(action, SemanticAction::Commit)),
                "the CFG driver, not the reusable body region, owns the per-iteration checkpoint"
            );
        }

        // The REPE/REPNE continuation consumes the iteration's own difference:
        // REP/REPE continues on `result == 0`, REPNE on `result != 0`. The
        // flag block's ZF and PF derivations are the same for both prefixes.
        let compares = |prefix| {
            let insn = RepMock {
                width: 32,
                prefix,
                ops: string_ops("SCAS", 32),
            };
            let entry = SemEntry::sem("SCAS", Pattern::Native, OpKind::None, Default::default());
            let (latch, carried_entry) = {
                let mut rec = ActionRecorder::new();
                let profile = profile_of(LONG64).unwrap();
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut rec,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile,
                    insn_va: 0x1000,
                    next_va: 0x1002,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                let effect =
                    crate::x86::lift(&mut ctx, &insn, &entry).expect("valid REP semantics");
                let repeat = effect.repeat().expect("SCAS repeat did not return a loop");
                (repeat.body().latch, repeat.body().entry)
            };
            let mut rec = ActionRecorder::new();
            let profile = profile_of(LONG64).unwrap();
            let mut state = NoState;
            let mut ctx = LiftCtx {
                emitter: &mut rec,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1002,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            assert_eq!(
                architectura_core::run_program(latch, &mut ctx, &insn, &carried_entry)
                    .expect("valid REP latch")
                    .kind(),
                ControlTransferKind::LoopLatch
            );
            let count = |wanted: CmpOp| {
                rec.actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Compare { op, .. } if *op == wanted))
                    .count()
            };
            (count(CmpOp::Eq), count(CmpOp::Ne))
        };
        let (repe_eq, repe_ne) = compares(architectura_core::RepPrefix::Rep);
        let (repne_eq, repne_ne) = compares(architectura_core::RepPrefix::RepNe);
        assert_eq!(
            (repe_eq, repne_ne),
            (repne_eq + 1, repe_ne + 1),
            "REPNE must invert the post-iteration continuation test"
        );
    }

    fn immop(v: u64, bits: u16) -> OperandView {
        immediate(v, bits)
    }

    /// The x87 transcendentals keep their implementation-accuracy opaque
    /// boundary with the correct stack effect (every other x87 row runs an
    /// exact `x87_exact.asem` program, tested in `archsem-ref`).
    #[test]
    fn x87_transcendentals_keep_named_opaque_boundaries() {
        struct X87Insn(u8);
        impl InsnView for X87Insn {
            fn operand_count(&self) -> usize {
                0
            }
            fn operand(&self, _: usize) -> OperandView {
                unreachable!("x87 transcendental has no decoded operands")
            }
            fn operand_width(&self) -> u16 {
                80
            }
            fn flow_control(&self) -> FlowClass {
                FlowClass::Sequential
            }
            fn byte_len(&self) -> usize {
                2
            }
            fn address(&self) -> u64 {
                0x1000
            }
            fn next_address(&self) -> u64 {
                0x1002
            }
            fn encoding(&self) -> Option<architectura_core::InsnEncoding> {
                architectura_core::InsnEncoding::new(&[0xD9, self.0])
            }
        }
        let st_bank = regmap::ST_BASE..regmap::ST_BASE + 8;
        let run = |insn: &X87Insn, m: &'static str| {
            let e = SemEntry::sem(m, Pattern::Native, OpKind::None, Default::default());
            record_with(|ctx| {
                ctx.next_va = insn.next_address();
                crate::x86::lift(ctx, insn, &e).expect("valid test semantics");
            })
        };
        let named = |r: &ActionRecorder, n: &str| r.actions.iter().any(|a| intrinsic_named(a, n));
        let n_top = |r: &ActionRecorder| {
            r.actions.iter().filter(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::X87_TOP)).count()
        };
        let wrote_st = |r: &ActionRecorder| {
            r.actions.iter().any(|a| {
                matches!(a, SemanticAction::WriteReg { reg, .. } if st_bank.contains(&reg.id.cid))
            })
        };
        for (m, modrm, nm, family, top_writes) in [
            ("FSIN", 0xFE, "x87.fsin", "x87.transcendental.unary", 0),
            ("FCOS", 0xFF, "x87.fcos", "x87.transcendental.unary", 0),
            ("F2XM1", 0xF0, "x87.f2xm1", "x87.transcendental.unary", 0),
            ("FPATAN", 0xF3, "x87.fpatan", "x87.transcendental.binary", 1),
            ("FYL2X", 0xF1, "x87.fyl2x", "x87.transcendental.binary", 1),
            (
                "FYL2XP1",
                0xF9,
                "x87.fyl2xp1",
                "x87.transcendental.binary",
                1,
            ),
            (
                "FSINCOS",
                0xFB,
                "x87.fsincos",
                "x87.transcendental.split",
                1,
            ),
            ("FPTAN", 0xF2, "x87.fptan", "x87.transcendental.unary", 1),
        ] {
            let r = run(&X87Insn(modrm), m);
            assert!(
                (named(&r, nm) || x87_boundary_named_in(&r, family))
                    && wrote_st(&r)
                    && n_top(&r) == top_writes,
                "{m}"
            );
        }
    }

    /// `SCAS`/`CMPS` compare + set subtraction flags + advance their pointer(s).
    #[test]
    fn scas_cmps_compare_and_advance() {
        let run = |m: &'static str| {
            let insn = MockInsn {
                ops: string_ops(m, 32),
                width: 32,
            };
            let e = SemEntry::sem(m, Pattern::Native, OpKind::None, Default::default());
            record_with(|ctx| {
                crate::x86::lift(ctx, &insn, &e).expect("valid test semantics");
            })
        };
        let scas = run("SCAS");
        assert!(
            scas.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Sub, .. })),
            "SCAS compares"
        );
        assert!(
            scas.actions.iter().any(
                |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::ZF)
            ),
            "SCAS sets ZF"
        );
        assert!(scas.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RDI)
        ));

        // DS:[rSI] is read unconditionally; ES:[rDI] is read once, before or
        // after it per the implementation-defined order (key 8851), so it
        // appears as two complementary guarded reads.
        let cmps = run("CMPS");
        let count =
            |pick: fn(&SemanticAction) -> bool| cmps.actions.iter().filter(|a| pick(a)).count();
        assert_eq!(
            count(|a| matches!(a, SemanticAction::Load { .. })),
            1,
            "CMPS reads DS:[rSI]"
        );
        assert_eq!(
            count(|a| matches!(a, SemanticAction::LoadCond { .. })),
            2,
            "CMPS reads ES:[rDI] on one side of it"
        );
        assert!(cmps.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RSI)
        ));
    }

    // ── Helpers for the SSSE3 / AVX SIMD families ──
    fn simd_rec(
        ops: Vec<OperandView>,
        w: u16,
        mn: &'static str,
        p: &'static SemProgram,
    ) -> ActionRecorder {
        record(
            &MockInsn { ops, width: w },
            &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
        )
        .1
    }
    fn n_inserts(r: &ActionRecorder) -> usize {
        r.actions
            .iter()
            .filter(|a| intrinsic_named(a, "vec.insert"))
            .count()
    }
    /// Phase-1 opaque→faithful: VEX/EVEX custom integer ops (per-lane mul-hi,
    /// unsigned average, SAD) fold with the right op counts at 256-bit width.
    #[test]
    fn vex_custom_int_structural() {
        use architectura_core::BinOp;
        let y = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let cnt = |r: &ActionRecorder, o: BinOp| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op, .. } if *op == o))
                .count()
        };
        assert_eq!(
            cnt(
                &simd_rec(vec![y(0), y(1), y(2)], 256, "VPMULHW", &VPMULHW),
                BinOp::MulWideS
            ),
            16
        );
        assert_eq!(
            cnt(
                &simd_rec(vec![y(0), y(1), y(2)], 256, "VPMULHUW", &VPMULHUW),
                BinOp::MulWideU
            ),
            16
        );
        let m = simd_rec(vec![y(0), y(1), y(2)], 256, "VPMULUDQ", &VPMULUDQ);
        assert_eq!(cnt(&m, BinOp::MulWideU), 4);
        assert_eq!(n_inserts(&m), 4);
        let average_shifts =
            |rec: &ActionRecorder, lane_bits| {
                rec.actions.iter().filter(|action| matches!(
                action,
                SemanticAction::BinOp { op: BinOp::LShr, bits, .. } if *bits == lane_bits
            )).count()
            };
        assert_eq!(
            average_shifts(
                &simd_rec(vec![y(0), y(1), y(2)], 256, "VPAVGB", &VPAVGB),
                16
            ),
            32
        );
        assert_eq!(
            average_shifts(
                &simd_rec(vec![y(0), y(1), y(2)], 256, "VPAVGW", &VPAVGW),
                32
            ),
            16
        );
        let s = simd_rec(vec![y(0), y(1), y(2)], 256, "VPSADBW", &VPSADBW);
        assert_eq!(cnt(&s, BinOp::SubSatU), 64); // 4 groups × 8 bytes × 2 abs-diff
        assert_eq!(n_inserts(&s), 4);
    }

    /// hi/lo qword moves: load/store/reg-reg forms distinguished by memory operand,
    /// VEX merge forms read src1.
    #[test]
    fn hilo_moves_qword_lanes() {
        let x = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let mem = || {
            OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                64,
            ))
        };
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 128 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let n = |r: &ActionRecorder, name: &str| {
            r.actions
                .iter()
                .filter(|a| intrinsic_named(a, name))
                .count()
        };
        let stores = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Store { .. }))
                .count()
        };
        // MOVLPS load (xmm,m64): 1 insert, 0 extract, a 64-bit load.
        let ld = run(vec![x(0), mem()], "MOVLPS", &MOVLPS);
        assert_eq!(n(&ld, "vec.insert"), 1);
        assert_eq!(n(&ld, "vec.extract"), 0);
        assert!(ld.actions.iter().any(
            |a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == 64)
        ));
        // MOVLPS store (m64,xmm): 1 extract, 1 store.
        let st = run(vec![mem(), x(1)], "MOVLPS", &MOVLPS);
        assert_eq!(n(&st, "vec.extract"), 1);
        assert_eq!(n(&st, "vec.insert"), 0);
        assert_eq!(stores(&st), 1);
        // MOVLHPS reg-reg: 1 extract + 1 insert.
        let rr = run(vec![x(0), x(1)], "MOVLHPS", &MOVLHPS);
        assert_eq!(n(&rr, "vec.extract"), 1);
        assert_eq!(n(&rr, "vec.insert"), 1);
        // VMOVLHPS 3-op: 1 extract + 1 insert.
        let v3 = run(vec![x(0), x(1), x(2)], "VMOVLHPS", &VMOVLHPS);
        assert_eq!(n(&v3, "vec.extract"), 1);
        assert_eq!(n(&v3, "vec.insert"), 1);
        // VMOVLPS load 3-op (dst,src1,m64) vs store 2-op (m64,src).
        let vld = run(vec![x(0), x(1), mem()], "VMOVLPS", &VMOVLPS);
        assert_eq!(n(&vld, "vec.insert"), 1);
        assert!(vld.actions.iter().any(
            |a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == 64)
        ));
        let vst = run(vec![mem(), x(1)], "VMOVLPS", &VMOVLPS);
        assert_eq!(n(&vst, "vec.extract"), 1);
        assert_eq!(stores(&vst), 1);
    }

    /// VEX/EVEX FP compare: imm8[3:0] predicate decode (bit 3 flips ordered/unordered,
    /// bit 4 collapsed), and the vector-mask (VEX) vs K-dest (EVEX) branch.
    #[test]
    fn vcmp_fp_predicate_and_dest() {
        let y = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let x = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let imm = |v: u64| immediate(v, 8);
        let run = |ops: Vec<OperandView>, w: u16, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: w },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let fpc = |r: &ActionRecorder, n: &str| {
            r.actions.iter().filter(|a| intrinsic_named(a, n)).count()
        };
        let wrote_k1 = |r: &ActionRecorder| {
            r.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
        };
        // VEX vector form: ymm dst → 8 lanes LT, no K write.
        let vec = run(vec![y(0), y(1), y(2), imm(1)], 256, "VCMPPS", &VCMPPS);
        assert_eq!(fpc(&vec, "fp.cmp.olt"), 8);
        assert!(!wrote_k1(&vec));
        // EVEX K-reg form: dst k1 (<128) → K branch, 8 compares + K write.
        let kf = run(vec![k(1), y(1), y(2), imm(1)], 256, "VCMPPS", &VCMPPS);
        assert_eq!(fpc(&kf, "fp.cmp.olt"), 8);
        assert!(wrote_k1(&kf));
        // Bit-3 decode: 8=EQ_UQ→ueq, 12=NEQ_OQ→one, 13=GE→oge.
        assert_eq!(
            fpc(
                &run(vec![y(0), y(1), y(2), imm(8)], 256, "VCMPPS", &VCMPPS),
                "fp.cmp.ueq"
            ),
            8
        );
        assert_eq!(
            fpc(
                &run(vec![y(0), y(1), y(2), imm(12)], 256, "VCMPPS", &VCMPPS),
                "fp.cmp.one"
            ),
            8
        );
        assert_eq!(
            fpc(
                &run(vec![y(0), y(1), y(2), imm(13)], 256, "VCMPPS", &VCMPPS),
                "fp.cmp.oge"
            ),
            8
        );
        // Bit-4 collapse: 16 (EQ_OS) ≡ 0 (oeq); 24 (EQ_US) ≡ 8 (ueq).
        assert_eq!(
            fpc(
                &run(vec![y(0), y(1), y(2), imm(16)], 256, "VCMPPS", &VCMPPS),
                "fp.cmp.oeq"
            ),
            8
        );
        assert_eq!(
            fpc(
                &run(vec![y(0), y(1), y(2), imm(24)], 256, "VCMPPS", &VCMPPS),
                "fp.cmp.ueq"
            ),
            8
        );
        // Scalar: VEX xmm → 1 compare; EVEX k → 1 compare + K write.
        assert_eq!(
            fpc(
                &run(vec![x(0), x(1), x(2), imm(4)], 128, "VCMPSS", &VCMPSS),
                "fp.cmp.une"
            ),
            1
        );
        let ks = run(vec![k(1), x(1), x(2), imm(4)], 128, "VCMPSS", &VCMPSS);
        assert_eq!(fpc(&ks, "fp.cmp.une"), 1);
        assert!(wrote_k1(&ks));
    }

    /// VEX/EVEX packed integer shifts: bit-shifts fold width-generically with a
    /// count<width Select; byte-shifts fold per-128-bit-lane with no Select.
    #[test]
    fn vex_imm_shift_family() {
        use architectura_core::BinOp;
        let v = |c: u32, w: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                w,
            ))
        };
        let imm = |x: u64| immediate(x, 8);
        let run = |ops: Vec<OperandView>, w: u16, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: w },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let shls = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::BinOp { op: BinOp::Shl, .. }))
                .count()
        };
        let selects = |r: &ActionRecorder| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Select { .. }))
        };
        // bit shift, imm count: 256-bit → 16 word lanes + a count<width Select.
        let y = run(vec![v(0, 256), v(1, 256), imm(8)], 256, "VPSLLW", &VPSLLW);
        assert_eq!(shls(&y), 16);
        assert!(selects(&y));
        // same program at 128-bit → 8 lanes.
        assert_eq!(
            shls(&run(
                vec![v(0, 128), v(1, 128), imm(8)],
                128,
                "VPSLLW",
                &VPSLLW
            )),
            8
        );
        // Byte shifts also guard the backend shift, one Select per 128-bit lane.
        assert_eq!(
            shls(&run(
                vec![v(0, 256), v(1, 256), imm(4)],
                256,
                "VPSLLDQ",
                &VPSLLDQ
            )),
            2
        );
        let xdq = run(vec![v(0, 128), v(1, 128), imm(4)], 128, "VPSLLDQ", &VPSLLDQ);
        assert_eq!(shls(&xdq), 1);
        assert!(selects(&xdq));
    }

    /// AVX-512 qword/unsigned int<->FP converts: asymmetric lane counts driven by the
    /// wide side, truncating vs MXCSR round tag, signed vs unsigned leaf.
    #[test]
    fn avx512_qword_cvt_shapes() {
        let v = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        // WIDENING: zmm dst (8 qwords) ← ymm src (8 f32).
        let r = simd_rec(vec![v(0, 512), v(1, 256)], 512, "VCVTPS2QQ", &VCVTPS2QQ);
        assert_eq!(n_named(&r, "fp.to_sint"), 8);
        assert_eq!(n_named(&r, "fp.to_sint.rtz"), 0);
        let r = simd_rec(vec![v(0, 512), v(1, 256)], 512, "VCVTTPS2UQQ", &VCVTTPS2UQQ);
        assert_eq!(n_named(&r, "fp.to_uint.rtz"), 8);
        // SAME(64): zmm f64 → zmm i64, 8 lanes.
        assert_eq!(
            n_named(
                &simd_rec(vec![v(0, 512), v(1, 512)], 512, "VCVTPD2QQ", &VCVTPD2QQ),
                "fp.to_sint"
            ),
            8
        );
        // NARROWING: ymm dst (8 f32) ← zmm src (8 i64).
        assert_eq!(
            n_named(
                &simd_rec(vec![v(0, 256), v(1, 512)], 512, "VCVTQQ2PS", &VCVTQQ2PS),
                "sint.to_fp"
            ),
            8
        );
        // udword same-width: 16 lanes on zmm.
        assert_eq!(
            n_named(
                &simd_rec(vec![v(0, 512), v(1, 512)], 512, "VCVTUDQ2PS", &VCVTUDQ2PS),
                "uint.to_fp"
            ),
            16
        );
        // scalar unsigned GPR dst.
        let g =
            |b: u16| OperandView::Register(RegisterDesc::physical(regmap::RAX, regmap::ARCH, b));
        assert_eq!(
            n_named(
                &simd_rec(vec![g(64), v(1, 128)], 64, "VCVTTSD2USI", &VCVTTSD2USI),
                "fp.to_uint.rtz"
            ),
            1
        );
    }

    /// F16C: faithful per-lane conversion and imm8-selected rounding.
    #[test]
    fn f16c_lowers_to_per_lane_fp_convert() {
        let v = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        // VCVTPH2PS: xmm dst (4 f32) ← 64-bit f16 src.
        let r = simd_rec(vec![v(0, 128), v(1, 64)], 128, "VCVTPH2PS", &VCVTPH2PS);
        assert_eq!(n_named(&r, "fp.convert"), 4);
        assert_eq!(n_named(&r, "x86.vcvtph2ps"), 0);
        // VCVTPS2PH: ymm src (8 f32) → 128-bit f16 dst.
        let run = |rounding| {
            simd_rec(
                vec![v(0, 128), v(1, 256), immediate(rounding, 8)],
                256,
                "VCVTPS2PH",
                &VCVTPS2PH,
            )
        };
        assert_eq!(n_named(&run(0), "fp.convert.rne"), 8);
        assert_eq!(n_named(&run(1), "fp.convert.rtn"), 8);
        assert_eq!(n_named(&run(2), "fp.convert.rtp"), 8);
        assert_eq!(n_named(&run(3), "fp.convert.rtz"), 8);
        assert_eq!(n_named(&run(4), "fp.convert"), 8);
        assert_eq!(n_named(&run(0), "x86.vcvtps2ph"), 0);
    }

    /// Scalar AVX-512 FP specials preserve the upper lanes; reciprocal
    /// estimates retain their implementation-defined opaque boundary.
    #[test]
    fn scalar_fp_opaque_dataflow() {
        let v = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let k = |c: u32| {
            OperandView::Register(RegisterDesc::physical(regmap::K_BASE + c, regmap::ARCH, 64))
        };
        let imm = |x: u64| immediate(x, 8);
        let run = |ops: Vec<OperandView>, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn { ops, width: 128 },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let has = |r: &ActionRecorder, n: &str| r.actions.iter().any(|a| intrinsic_named(a, n));
        let merged =
            |r: &ActionRecorder| r.actions.iter().any(|a| intrinsic_named(a, "vec.insert"));
        let wrote_k1 = |r: &ActionRecorder| {
            r.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::K_BASE + 1))
        };
        // Exact unary, binary and immediate forms merge their scalar result.
        let r = run(vec![v(0), v(1), v(2)], "VGETEXPSS", &VGETEXPSS);
        assert!(!has(&r, "x86.vgetexpps") && merged(&r));
        let r = run(vec![v(0), v(1), v(2)], "VSCALEFSD", &VSCALEFSD);
        assert!(!has(&r, "x86.vscalefpd") && merged(&r));
        let r = run(vec![v(0), v(1), v(2), imm(1)], "VGETMANTSS", &VGETMANTSS);
        assert!(!has(&r, "x86.vgetmantps") && merged(&r));
        let r = run(vec![v(0), v(1), v(2), imm(2)], "VRANGESD", &VRANGESD);
        assert!(!has(&r, "x86.vrangepd") && merged(&r));
        // VFPCLASS → K reg (no merge).
        let r = run(vec![k(1), v(0), imm(3)], "VFPCLASSSS", &VFPCLASSSS);
        assert!(wrote_k1(&r));
        // Reciprocal estimates: SSE 2-op and VEX 3-op share the intrinsic name.
        assert!(has(&run(vec![v(0), v(1)], "RCPSS", &RCPSS), "x86.rcpss"));
        assert!(has(
            &run(vec![v(0), v(1), v(2)], "VRCPSS", &VRCPSS),
            "x86.rcpss"
        ));
        // Packed vs scalar RNDSCALE / FIXUPIMM.
        let _p = run(vec![v(0), v(1), imm(0x13)], "VRNDSCALEPS", &VRNDSCALEPS);
        let s = run(
            vec![v(0), v(1), v(2), imm(0x13)],
            "VRNDSCALESS",
            &VRNDSCALESS,
        );
        assert!(merged(&s));
        assert!(!has(
            &run(vec![v(0), v(1), v(2), imm(2)], "VFIXUPIMMPS", &VFIXUPIMMPS),
            "x86.vfixupimmps"
        ));
        let s = run(vec![v(0), v(1), v(2), imm(2)], "VFIXUPIMMSD", &VFIXUPIMMSD);
        assert!(!has(&s, "x86.vfixupimmsd") && merged(&s));
    }

    /// `CMPXCHG8B`/`CMPXCHG16B`: load the wide operand, compare both halves against
    /// the `rDX:rAX` pair, set `ZF`, store the exchange result, and update the
    /// accumulator pair on failure. (Only `ZF` is written among the flags.)
    #[test]
    fn cmpxchg_double_width() {
        let cmp_eq = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Compare { op: CmpOp::Eq, .. }))
                .count()
        };
        let writes_cid = |r: &ActionRecorder, cid: u32| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
        };
        let loads = |r: &ActionRecorder, bits: u16| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Load { request, .. } if request.data_width_bits == bits))
        };
        let stores = |r: &ActionRecorder| {
            r.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Store { .. }))
        };
        for (mn, prog, full) in [
            ("CMPXCHG8B", &CMPXCHG8B, 64u16),
            ("CMPXCHG16B", &CMPXCHG16B, 128u16),
        ] {
            let mem = OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                full,
            ));
            let rec = simd_rec(vec![mem], full, mn, prog);
            assert!(loads(&rec, full), "{mn} loads the {full}-bit operand");
            assert_eq!(cmp_eq(&rec), 2, "{mn} compares both halves");
            assert!(writes_cid(&rec, regmap::ZF), "{mn} writes ZF");
            assert!(stores(&rec), "{mn} stores the exchange result");
            for cid in [regmap::RAX, regmap::RDX] {
                assert!(
                    rec.actions.iter().any(|action| matches!(
                        action,
                        SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == cid
                    )),
                    "{mn} updates accumulator register {cid} on failure"
                );
            }
        }
    }

    /// Every SSSE3/SSE2 special-lane program records without panicking (exercises the
    /// interpreter — catches out-of-range slots / bad ImmExprs) and builds the right
    /// number of output lanes for a 128-bit form.
    #[test]
    fn ssse3_special_lane_families_structural() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let ib = |x: u64| immediate(x, 8);
        let two = || vec![vv(0), vv(1)];
        let checks: &[(&'static str, &'static SemProgram, Vec<OperandView>, usize)] = &[
            ("PMADDWD", &PMADDWD, two(), 4),     // 4 dword lanes
            ("PMADDUBSW", &PMADDUBSW, two(), 8), // 8 word lanes
            ("PHADDW", &PHADDW, two(), 8),
            ("PHADDD", &PHADDD, two(), 4),
            ("PHSUBW", &PHSUBW, two(), 8),
            ("PHADDSW", &PHADDSW, two(), 8),
            ("PMULHRSW", &PMULHRSW, two(), 8),
            (
                "PSIGNB",
                program_for("PSIGNB").expect("PSIGNB is generated"),
                two(),
                16,
            ),
            (
                "PSIGND",
                program_for("PSIGND").expect("PSIGND is generated"),
                two(),
                4,
            ),
            (
                "PACKSSWB",
                program_for("PACKSSWB").expect("PACKSSWB is generated"),
                two(),
                16,
            ), // word→byte: 16 output bytes
            (
                "PACKSSDW",
                program_for("PACKSSDW").expect("PACKSSDW is generated"),
                two(),
                8,
            ), // dword→word: 8 output words
            (
                "PACKUSWB",
                program_for("PACKUSWB").expect("PACKUSWB is generated"),
                two(),
                16,
            ),
            (
                "PUNPCKLBW",
                program_for("PUNPCKLBW").expect("PUNPCKLBW is generated"),
                two(),
                16,
            ),
            (
                "PUNPCKHQDQ",
                program_for("PUNPCKHQDQ").expect("PUNPCKHQDQ is generated"),
                two(),
                2,
            ),
            (
                "PALIGNR",
                program_for("PALIGNR").expect("PALIGNR is generated"),
                vec![vv(0), vv(1), ib(5)],
                16,
            ),
            ("PSHUFB", &PSHUFB, two(), 16),
            (
                "PSHUFLW",
                program_for("PSHUFLW").expect("PSHUFLW is generated"),
                vec![vv(0), vv(1), ib(0x1B)],
                4,
            ), // only the 4 shuffled words
            (
                "PSHUFHW",
                program_for("PSHUFHW").expect("PSHUFHW is generated"),
                vec![vv(0), vv(1), ib(0x1B)],
                4,
            ),
            (
                "UNPCKLPS",
                program_for("UNPCKLPS").expect("UNPCKLPS is generated"),
                two(),
                4,
            ),
            (
                "UNPCKHPD",
                program_for("UNPCKHPD").expect("UNPCKHPD is generated"),
                two(),
                2,
            ),
        ];
        for (mn, p, ops, lanes) in checks {
            let rec = simd_rec(ops.clone(), 128, mn, p);
            assert_eq!(n_inserts(&rec), *lanes, "{mn} builds {lanes} output lanes");
        }
    }

    /// The AVX V-forms are width-generic: a 256-bit form doubles the lane count of
    /// the 128-bit form (one program serves both).
    #[test]
    fn avx_vform_width_generic() {
        let vv = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        // VPMADDWD: 128→4 dwords, 256→8.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 128), vv(1, 128), vv(2, 128)],
                128,
                "VPMADDWD",
                &VPMADDWD
            )),
            4
        );
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256)],
                256,
                "VPMADDWD",
                &VPMADDWD
            )),
            8
        );
        // VPHADDW: 128→8, 256→16 (per-128-lane).
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256)],
                256,
                "VPHADDW",
                &VPHADDW
            )),
            16
        );
        // VPACKSSWB: 256→32 bytes; VPUNPCKLBW: 256→32.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256)],
                256,
                "VPACKSSWB",
                program_for("VPACKSSWB").expect("VPACKSSWB is generated")
            )),
            32
        );
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256)],
                256,
                "VPUNPCKLBW",
                program_for("VPUNPCKLBW").expect("VPUNPCKLBW is generated")
            )),
            32
        );
    }

    /// AVX permute / shuffle / blend / insert-extract families record correctly.
    #[test]
    fn avx_permute_shuffle_blend_structural() {
        let vv = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        let ib = |x: u64| immediate(x, 8);
        // VPERMILPS imm (op2 = imm) → 8 dword lanes for ymm; var (op2 = vector) → 8.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), ib(0x1B)],
                256,
                "VPERMILPS",
                &VPERMILPS
            )),
            8
        );
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256)],
                256,
                "VPERMILPS",
                &VPERMILPS
            )),
            8
        );
        // VPERMILPD imm → 4 qwords (ymm).
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), ib(0x5)],
                256,
                "VPERMILPD",
                &VPERMILPD
            )),
            4
        );
        // VSHUFPS 128 → 4; VSHUFPD 256 → 4.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 128), vv(1, 128), vv(2, 128), ib(0x1B)],
                128,
                "VSHUFPS",
                program_for("VSHUFPS").expect("VSHUFPS is generated")
            )),
            4
        );
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256), ib(0x5)],
                256,
                "VSHUFPD",
                program_for("VSHUFPD").expect("VSHUFPD is generated")
            )),
            4
        );
        // VPERM2I128 256 → 2 halves.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256), ib(0x20)],
                256,
                "VPERM2I128",
                &VPERM2I128
            )),
            2
        );
        // VINSERT/VEXTRACT 128 → one lane.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 128), ib(1)],
                256,
                "VINSERTI128",
                &VINSERTI128
            )),
            1
        );
        let ext = simd_rec(
            vec![vv(0, 128), vv(1, 256), ib(1)],
            128,
            "VEXTRACTI128",
            &VEXTRACTI128,
        );
        assert_eq!(
            ext.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.extract"))
                .count(),
            1
        );
        // VPBLENDD 256 → 8 dword blends; VBLENDPD 256 → 4.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256), ib(0xAA)],
                256,
                "VPBLENDD",
                &generated_blend_sse_programs::VPBLENDD
            )),
            8
        );
        assert_eq!(
            n_inserts(&simd_rec(
                vec![vv(0, 256), vv(1, 256), vv(2, 256), ib(0xA)],
                256,
                "VBLENDPD",
                &generated_blend_sse_programs::VBLENDPD
            )),
            4
        );
    }

    /// `VPERMQ`/`VPERMPD` dispatch on operand 2: an immediate → the within-256-lane
    /// permute (pure extract/insert, no arithmetic); a register → the cross-lane
    /// qword gather (runtime index arithmetic). Routing the variable form to the imm
    /// body would evaluate `ImmOfOperand` on a register (garbage).
    #[test]
    fn vpermq_dispatches_imm_vs_variable() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        let imm_form = simd_rec(
            vec![vv(0), vv(1), immediate(0x1B, 8)],
            256,
            "VPERMQ",
            &VPERMQ,
        );
        assert_eq!(n_inserts(&imm_form), 4, "imm form: 4 qword lanes");
        let var_form = simd_rec(vec![vv(0), vv(1), vv(2)], 256, "VPERMQ", &VPERMQ);
        assert_eq!(n_inserts(&var_form), 4, "var form: 4 qword lanes");
        let vector_shifts = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|action| {
                    matches!(
                        action,
                        SemanticAction::BinOp {
                            op: BinOp::Shl | BinOp::LShr,
                            bits: 256,
                            ..
                        }
                    )
                })
                .count()
        };
        assert_eq!(
            vector_shifts(&imm_form),
            0,
            "imm form is pure extract/insert"
        );
        assert_eq!(
            vector_shifts(&var_form),
            8,
            "variable form computes the index shift and extracts the lane"
        );
    }

    /// `VPGATHERQD` derives its element count from the INDEX register width (the xmm
    /// destination is 128-bit in both VEX.128 and VEX.256 forms) — the whole point of
    /// `ImmExpr::MemIndexWidth`.
    #[test]
    fn vpgatherqd_index_width_drives_lane_count() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let mem = |idx_bits: u16| {
            OperandView::Memory(architectura_core::MemoryView {
                base: Some(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
                index: Some((
                    RegisterDesc::physical(regmap::VEC_BASE + 2, regmap::ARCH, idx_bits),
                    8,
                )),
                index_signed: false,
                displacement: 0,
                size_bits: 32,
                segment: None,
                writeback: architectura_core::Writeback::None,
                space: architectura_core::AddrSpace::Data,
            })
        };
        let loads = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::LoadCond { .. }))
                .count()
        };
        // vm64y (256-bit index) → 4 qword indices → 4 dword loads.
        let ymm_idx = simd_rec(vec![vv(0), mem(256), vv(1)], 128, "VPGATHERQD", &VPGATHERQD);
        assert_eq!(loads(&ymm_idx), 4, "256-bit index → 4 lanes");
        assert_eq!(
            n_inserts(&ymm_idx),
            16,
            "eight mask-normalization inserts and destination + mask updates per lane"
        );
        // vm64x (128-bit index) → 2 qword indices → 2 loads (same program).
        let xmm_idx = simd_rec(vec![vv(0), mem(128), vv(1)], 128, "VPGATHERQD", &VPGATHERQD);
        assert_eq!(loads(&xmm_idx), 2, "128-bit index → 2 lanes");
        // mask register (op2) zeroed on completion.
        assert!(ymm_idx.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE + 1)));
    }

    /// `PCMP{E,I}STR{I,M}` — the SSE4.2 string state machine as data. No opaque
    /// intrinsic: the recorded stream is pure extract/compare/select/insert. This
    /// exercises the interpreter (catches bad slots / ImmExprs), pins the aggregation
    /// dispatch on imm8[3:2], the data-driven element size on imm8[0], the output
    /// register (ECX vs XMM0) and the six status-flag writes.
    #[test]
    fn pcmpstr_faithful_structural() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let rec = |imm: u64, mn: &'static str, p: &'static SemProgram| {
            record(
                &MockInsn {
                    ops: vec![vv(0), vv(1), immediate(imm, 8)],
                    width: 128,
                },
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };
        let n_ext = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| intrinsic_named(a, "vec.extract"))
                .count()
        };
        // Flag writes are 1-bit register writes; output GPR/xmm writes are wider.
        let n_flags = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.bits == 1))
                .count()
        };
        let writes = |r: &ActionRecorder, cid: u32, min_bits: u16| {
            r.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid && reg.bits >= min_bits))
        };

        // Aggregation dispatch (imm8[3:2]) shapes the compare matrix (byte forms).
        let each = rec(0x08, "PCMPISTRI", &PCMPISTRI); // EqualEach: diagonal (N)
        let ranges = rec(0x04, "PCMPISTRI", &PCMPISTRI); // Ranges: (N/2)·N
        let any = rec(0x00, "PCMPISTRI", &PCMPISTRI); // EqualAny: N·N
        let ord = rec(0x0C, "PCMPISTRI", &PCMPISTRI); // EqualOrdered: N·N flat
        assert!(n_ext(&each) < n_ext(&ranges), "EqualEach < Ranges");
        assert!(n_ext(&ranges) < n_ext(&any), "Ranges < EqualAny");
        assert!(n_ext(&any) <= n_ext(&ord), "EqualAny <= EqualOrdered");

        // Element size is data-driven via ImmExpr: 8 words (imm8[0]=1) < 16 bytes.
        let each_word = rec(0x09, "PCMPISTRI", &PCMPISTRI);
        assert!(
            n_ext(&each_word) < n_ext(&each),
            "word form has half the lanes"
        );

        // Every form writes all six status flags and its index register (ECX).
        for imm in [0x00u64, 0x04, 0x08, 0x0C] {
            let ri = rec(imm, "PCMPISTRI", &PCMPISTRI);
            assert_eq!(n_flags(&ri), 6, "STRI writes CF/ZF/SF/OF/AF/PF");
            assert!(writes(&ri, regmap::RCX, 32), "STRI writes ECX index");
            let re = rec(imm, "PCMPESTRI", &PCMPESTRI);
            assert!(writes(&re, regmap::RCX, 32), "E-form STRI writes ECX");
        }

        // STRM writes XMM0; the element-mask form (imm8[6]=1) expands one insert per
        // byte lane, the bit-mask form (imm8[6]=0) does not.
        let m_bits = rec(0x08, "PCMPISTRM", &PCMPISTRM);
        let m_elem = rec(0x48, "PCMPISTRM", &PCMPISTRM);
        assert!(
            writes(&m_bits, regmap::VEC_BASE, 128),
            "STRM writes XMM0 (bit-mask)"
        );
        assert!(
            writes(&m_elem, regmap::VEC_BASE, 128),
            "STRM writes XMM0 (element-mask)"
        );
        assert_eq!(
            n_inserts(&m_elem) - n_inserts(&m_bits),
            16,
            "byte element-mask inserts 16 lanes"
        );
    }

    fn n_named(r: &ActionRecorder, name: &str) -> usize {
        r.actions
            .iter()
            .filter(|a| intrinsic_named(a, name))
            .count()
    }

    /// The SSE3/SSE4.1/AVX remainder programs all record without panicking (each
    /// exercises the interpreter end-to-end) and build the right lane structure.
    #[test]
    fn sse_avx_remainder_structural() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let g = |bits: u16| {
            OperandView::Register(RegisterDesc::physical(regmap::RAX, regmap::ARCH, bits))
        };
        let ib = |x: u64| immediate(x, 8);
        // An FP binary operation in either shape the recorder produces. A
        // program that binds the IEEE status gets `IntrinsicMulti` (two
        // outputs, value and status) instead of the structured `FpBinOp`, and
        // under dynamic rounding both carry the same untagged name — so the
        // count is what the operation *is*, not which shape it took. These
        // routes fold their status into MXCSR, hence the second arm.
        let fpop = |r: &ActionRecorder, o: FpOp| {
            let untagged = fp_untagged_intrinsic_name(o);
            r.actions
                .iter()
                .filter(|a| {
                    matches!(a, SemanticAction::FpBinOp { op, .. } if *op == o)
                        || intrinsic_named(a, untagged)
                })
                .count()
        };
        // Horizontal FP: HADDPS → 4 fp adds, HADDPD → 2.
        assert_eq!(
            fpop(
                &simd_rec(vec![vv(0), vv(1)], 128, "HADDPS", &HADDPS),
                FpOp::Add
            ),
            4
        );
        assert_eq!(
            fpop(
                &simd_rec(vec![vv(0), vv(1)], 128, "HADDPD", &HADDPD),
                FpOp::Add
            ),
            2
        );
        // ADDSUBPS: 2 subtracts (even) + 2 adds (odd).
        let rec = simd_rec(vec![vv(0), vv(1)], 128, "ADDSUBPS", &ADDSUBPS);
        assert_eq!(fpop(&rec, FpOp::Sub), 2);
        assert_eq!(fpop(&rec, FpOp::Add), 2);
        // MOVDDUP → 2 qword inserts; MOVSHDUP → 4 dword inserts.
        assert_eq!(
            n_inserts(&simd_rec(vec![vv(0), vv(1)], 128, "MOVDDUP", &MOVDDUP)),
            2
        );
        assert_eq!(
            n_inserts(&simd_rec(vec![vv(0), vv(1)], 128, "MOVSHDUP", &MOVSHDUP)),
            4
        );
        // DPPS: 4 products, 3 intermediate sums, and 4 output lanes.
        let rec = simd_rec(vec![vv(0), vv(1), ib(0xFF)], 128, "DPPS", &DPPS);
        assert_eq!(fpop(&rec, FpOp::Mul), 4);
        assert_eq!(fpop(&rec, FpOp::Add), 3);
        assert_eq!(n_inserts(&rec), 11);
        // INSERTPS (reg source) records the dword shuffle+zeroing.
        assert!(
            simd_rec(vec![vv(0), vv(1), ib(0x00)], 128, "INSERTPS", &INSERTPS)
                .actions
                .iter()
                .any(|a| intrinsic_named(a, "vec.insert"))
        );
        // EXTRACTPS → one extract to a GPR32.
        assert_eq!(
            simd_rec(
                vec![g(32), vv(0), ib(2)],
                128,
                "EXTRACTPS",
                program_for("EXTRACTPS").expect("EXTRACTPS program is generated"),
            )
            .actions
            .iter()
            .filter(|a| intrinsic_named(a, "vec.extract"))
            .count(),
            1
        );
        // PMOVSXBW → 8 sign-extends; PMULDQ → 2 signed wide muls.
        assert_eq!(
            simd_rec(
                vec![vv(0), vv(1)],
                128,
                "PMOVSXBW",
                program_for("PMOVSXBW").expect("PMOVSXBW program is generated"),
            )
            .actions
            .iter()
            .filter(|a| matches!(
                a,
                SemanticAction::Convert {
                    kind: crate::record::ConvertKind::Sext,
                    ..
                }
            ))
            .count(),
            8
        );
        assert_eq!(
            simd_rec(vec![vv(0), vv(1)], 128, "PMULDQ", &PMULDQ)
                .actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::BinOp {
                        op: BinOp::MulWideS,
                        ..
                    }
                ))
                .count(),
            2
        );
        // PEXTRB → one extract; VPBROADCASTB → a broadcast.
        assert_eq!(
            simd_rec(
                vec![g(32), vv(0), ib(3)],
                128,
                "PEXTRB",
                program_for("PEXTRB").expect("PEXTRB program is generated"),
            )
            .actions
            .iter()
            .filter(|a| intrinsic_named(a, "vec.extract"))
            .count(),
            1
        );
        let y = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                256,
            ))
        };
        assert_eq!(
            n_inserts(&simd_rec(
                vec![y(0), y(1)],
                256,
                "VPBROADCASTB",
                program_for("VPBROADCASTB").expect("broadcast program is generated")
            )),
            32,
            "VPBROADCASTB splats byte[0] to 32 lanes"
        );
        // VPERMT2D 256 → 8 dword lanes; VPLZCNTD 256 → 8 clz.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![
                    OperandView::Register(RegisterDesc::physical(
                        regmap::VEC_BASE,
                        regmap::ARCH,
                        256
                    )),
                    OperandView::Register(RegisterDesc::physical(
                        regmap::VEC_BASE + 1,
                        regmap::ARCH,
                        256
                    )),
                    OperandView::Register(RegisterDesc::physical(
                        regmap::VEC_BASE + 2,
                        regmap::ARCH,
                        256
                    ))
                ],
                256,
                "VPERMT2D",
                &generated_avx_permute_programs::VPERMT2D
            )),
            8
        );
    }

    /// `PTEST` sets `ZF=(a&b)==0` and `CF=(b&~a)==0`; `VTESTPS` tests only sign bits.
    #[test]
    fn ptest_sets_zf_cf() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let rec = simd_rec(
            vec![vv(0), vv(1)],
            128,
            "PTEST",
            program_for("PTEST").expect("PTEST program is generated"),
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::BinOp { op: BinOp::And, .. })),
            "PTEST computes a&b"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::AndNot,
                    ..
                }
            )),
            "PTEST computes b&~a"
        );
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::ZF)
        ));
        assert!(rec.actions.iter().any(
            |a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::CF)
        ));
    }

    /// `ROUNDPS`'s imm8 selects the rounding mode (recorded as a tagged `fp.round.*`
    /// intrinsic), and bit 2 defers to MXCSR (`fp.round`).
    #[test]
    fn roundps_imm_selects_rounding_mode() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let run = |imm: u64| {
            simd_rec(
                vec![vv(0), vv(1), immediate(imm, 8)],
                128,
                "ROUNDPS",
                &ROUNDPS,
            )
        };
        assert_eq!(n_named(&run(0), "fp.round.rne"), 4, "imm[1:0]=0 → nearest");
        assert_eq!(n_named(&run(1), "fp.round.rtn"), 4, "imm[1:0]=1 → down");
        assert_eq!(n_named(&run(2), "fp.round.rtp"), 4, "imm[1:0]=2 → up");
        assert_eq!(n_named(&run(3), "fp.round.rtz"), 4, "imm[1:0]=3 → truncate");
        assert_eq!(n_named(&run(4), "fp.round"), 4, "imm bit2 set → MXCSR");
    }

    /// `CVTTPS2DQ` (truncate) and the MXCSR-rounded `CVTPS2DQ` are no longer conflated:
    /// the truncating form records `fp.to_sint.rtz`, the rounded form plain `fp.to_sint`.
    #[test]
    fn cvt_truncate_vs_round_distinct() {
        let vv = |c: u32| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                128,
            ))
        };
        let trunc = simd_rec(vec![vv(0), vv(1)], 128, "CVTTPS2DQ", &CVTTPS2DQ);
        assert_eq!(n_named(&trunc, "fp.to_sint.rtz"), 4, "CVTTPS2DQ truncates");
        assert_eq!(n_named(&trunc, "fp.to_sint"), 0);
        let round = simd_rec(vec![vv(0), vv(1)], 128, "CVTPS2DQ", &CVTPS2DQ);
        assert_eq!(
            n_named(&round, "fp.to_sint"),
            4,
            "CVTPS2DQ uses MXCSR rounding"
        );
        assert_eq!(n_named(&round, "fp.to_sint.rtz"), 0);
    }

    /// `VMASKMOVPS` dispatches on which operand is memory: a memory *destination* is
    /// the store form (predicated `StoreCond`, no unconditional store); a memory
    /// *source* is the load form (non-faulting `LoadCond`).
    #[test]
    fn vmaskmov_load_store_dispatch() {
        let vv = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        let mem = || {
            OperandView::Memory(architectura_core::MemoryView::base(
                RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                256,
            ))
        };
        // Store: op0 = memory, op1 = mask, op2 = src → 8 predicated stores, no plain store.
        let st = simd_rec(
            vec![mem(), vv(1, 256), vv(2, 256)],
            256,
            "VMASKMOVPS",
            &generated_masked_memory_programs::VMASKMOVPS,
        );
        assert_eq!(
            st.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::StoreCond { .. }))
                .count(),
            8,
            "store form: 8 conditional stores"
        );
        assert_eq!(
            st.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Store { .. }))
                .count(),
            0,
            "no unconditional store"
        );
        // Load: op0 = dst, op1 = mask, op2 = memory. The profile choice gates
        // the full-width load or the eight element loads.
        let ld = simd_rec(
            vec![vv(0, 256), vv(1, 256), mem()],
            256,
            "VMASKMOVPS",
            &generated_masked_memory_programs::VMASKMOVPS,
        );
        let load_widths: Vec<_> = ld
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::LoadCond { request, .. } => Some(request.data_width_bits),
                _ => None,
            })
            .collect();
        assert_eq!(load_widths, [256, 32, 32, 32, 32, 32, 32, 32, 32]);
        assert_eq!(
            ld.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Load { .. }))
                .count(),
            0,
            "no unconditional (faulting) load"
        );
    }

    /// `CRC32` is scalar, so its recorded stream can be *executed* by `eval_stream`
    /// and checked against a reference CRC-32C (reflected, poly 0x82F63B78).
    #[test]
    fn crc32_executes_correctly() {
        fn ref_crc32c(seed: u32, bytes: &[u8]) -> u32 {
            let mut crc = seed;
            for &b in bytes {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = 0u32.wrapping_sub(crc & 1);
                    crc = (crc >> 1) ^ (0x82F63B78 & mask);
                }
            }
            crc
        }
        let r = |c: u32, bits: u16| {
            OperandView::Register(RegisterDesc::physical(c, regmap::ARCH, bits))
        };
        // CRC32 r32, r/m8 — op0 = RAX (seed & dest), op1 = RBX (source byte).
        let insn = MockInsn {
            ops: vec![r(regmap::RAX, 32), r(regmap::RBX, 8)],
            width: 32,
        };
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("CRC32", Pattern::Nop, OpKind::None, Default::default()).program(&CRC32),
        );
        for (seed, byte) in [
            (0u32, 0x00u8),
            (0xFFFF_FFFF, 0xAB),
            (0x1234_5678, 0xCD),
            (0, 0xFF),
        ] {
            let got = eval_stream(
                &rec,
                &[(regmap::RAX, seed as u64), (regmap::RBX, byte as u64)],
                regmap::RAX,
            ) as u32;
            assert_eq!(
                got,
                ref_crc32c(seed, &[byte]),
                "CRC32 seed={seed:#x} byte={byte:#x}"
            );
        }
        // The SDM's "Flags Affected" section for CRC32 reads "None". This test
        // previously asserted the opposite — that all six status flags were
        // cleared — which pinned a bug rather than the architecture. Every
        // status flag must now be left untouched.
        for cid in [
            regmap::CF,
            regmap::OF,
            regmap::SF,
            regmap::ZF,
            regmap::AF,
            regmap::PF,
        ] {
            assert!(
                !rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. }
                        if reg.id == regmap::flag(cid).id
                )),
                "CRC32 affects no flags, but status flag cid {cid} was written"
            );
        }
    }

    /// The Tier 1 + Tier 2 faithful families record without panicking (exercises
    /// the interpreter — catches OOB slots / bad ImmExprs / the compress shift guard)
    /// and build the expected structure.
    #[test]
    fn tier12_faithful_structural() {
        let v = |c: u32, b: u16| {
            OperandView::Register(RegisterDesc::physical(
                regmap::VEC_BASE + c,
                regmap::ARCH,
                b,
            ))
        };
        let ib = |x: u64| immediate(x, 8);
        // Wide bitwise value-producing ops. `UnOp` counts too: the minterm
        // masks are built with `neg` (was `sub(0, x)`), so a `BinOp`-only
        // tally under-reports the same structure.
        let bins = |r: &ActionRecorder| {
            r.actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        SemanticAction::BinOp { .. } | SemanticAction::UnOp { .. }
                    )
                })
                .count()
        };
        // VPTERNLOGD imm=0xCA (a real truth table): 3 src reads + 8 minterms; whole-reg bitwise, 0 lanes-loop.
        let rec = simd_rec(
            vec![v(0, 512), v(1, 512), v(2, 512), ib(0xCA)],
            512,
            "VPTERNLOGD",
            &VPTERNLOGD,
        );
        assert!(
            bins(&rec) >= 40,
            "VPTERNLOG is a sum-of-8-minterms of wide bitwise ops"
        );
        assert_eq!(
            rec.actions
                .iter()
                .filter(|a| matches!(
                    a,
                    SemanticAction::UnOp {
                        op: architectura_core::UnOp::Not,
                        bits: 512,
                        ..
                    }
                ))
                .count(),
            3,
            "~A,~B,~C"
        );
        // PHMINPOSUW: min-reduce over 7 candidates → 7 selects (×2), no panic.
        assert!(
            bins(&simd_rec(
                vec![v(0, 128), v(1, 128)],
                128,
                "PHMINPOSUW",
                &PHMINPOSUW
            )) >= 1
        );
        // PCLMULQDQ: 64 XOR-accumulate iterations → 64 inserts into the accumulator lane.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![v(0, 128), v(1, 128), ib(0)],
                128,
                "PCLMULQDQ",
                &PCLMULQDQ
            )),
            64
        );
        // MPSADBW: 8 output words.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![v(0, 128), v(1, 128), ib(0)],
                128,
                "MPSADBW",
                &MPSADBW
            )),
            8
        );
        // VPCONFLICTD ymm records without panic and writes the destination (the
        // broadcast/compare/reduce lower to many per-lane ops, so no exact count).
        assert!(
            simd_rec(vec![v(0, 256), v(1, 256)], 256, "VPCONFLICTD", &VPCONFLICTD)
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { .. }))
        );
        // SHA1RNDS4 imm=0 (Ch): records without panic and writes the dst.
        assert!(simd_rec(
            vec![v(0, 128), v(1, 128), ib(0)],
            128,
            "SHA1RNDS4",
            &SHA1RNDS4
        )
        .actions
        .iter()
        .any(|a| matches!(a, SemanticAction::WriteReg { .. })));
        // SHA256RNDS2 reads implicit XMM0 (the round constants).
        assert!(
            simd_rec(vec![v(0, 128), v(1, 128)], 128, "SHA256RNDS2", &SHA256RNDS2)
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { .. }))
        );
        // GF2P8MULB: 16 byte lanes → 16 inserts (nested bit loop inside).
        assert_eq!(
            n_inserts(&simd_rec(
                vec![v(0, 128), v(1, 128)],
                128,
                "GF2P8MULB",
                &GF2P8MULB
            )),
            16
        );
        // GF2P8AFFINEQB: 16 byte lanes.
        assert_eq!(
            n_inserts(&simd_rec(
                vec![v(0, 128), v(1, 128), ib(0)],
                128,
                "GF2P8AFFINEQB",
                &GF2P8AFFINEQB
            )),
            16
        );
        // VPCOMPRESSD / VPEXPANDD register forms record without panic (Shl guard holds).
        assert!(
            simd_rec(vec![v(0, 256), v(1, 256)], 256, "VPCOMPRESSD", &VPCOMPRESSD)
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { .. }))
        );
        assert!(
            simd_rec(vec![v(0, 256), v(1, 256)], 256, "VPEXPANDD", &VPEXPANDD)
                .actions
                .iter()
                .any(|a| matches!(a, SemanticAction::WriteReg { .. }))
        );
    }

    // ── Flag helpers for the arithmetic/BMI programs. Flag registers share `cid`s
    //    with GPRs (`CF==1==RCX`), so the `RegisterRole` discriminates them. ──
    use architectura_core::RegisterRole;
    fn wrote_flag(rec: &ActionRecorder, cid: u32) -> bool {
        rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid && reg.id.role == RegisterRole::Flag))
    }
    fn wrote_gpr(rec: &ActionRecorder, cid: u32) -> bool {
        rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid && reg.id.role == RegisterRole::Physical))
    }
    /// The value last written to flag `cid` is a computed `Temp` (data-dependent),
    /// not the `Imm(0)` the `Logic` recipe hardcodes — proof a later `WriteFlag`
    /// overrode it.
    fn last_flag_is_temp(rec: &ActionRecorder, cid: u32) -> bool {
        matches!(
            rec.actions.iter().rev().find(|a| matches!(a, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid && reg.id.role == RegisterRole::Flag)),
            Some(SemanticAction::WriteReg { value: ValueRef::Temp(_), .. })
        )
    }
    fn has_cmp(rec: &ActionRecorder, want: CmpOp) -> bool {
        rec.actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Compare { op, .. } if *op == want))
    }

    type ConcreteState = std::collections::HashMap<RegisterId, (u128, u16)>;
    type ConcreteTemps = std::collections::HashMap<u32, (u128, u16)>;

    fn concrete_mask(bits: u16) -> u128 {
        if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        }
    }

    fn concrete_signed(value: u128, bits: u16) -> i128 {
        let value = value & concrete_mask(bits);
        if bits == 128 || value & (1u128 << (bits - 1)) != 0 {
            (value | !concrete_mask(bits)) as i128
        } else {
            value as i128
        }
    }

    fn concrete_value(
        value: &ValueRef,
        temps: &ConcreteTemps,
        inputs: &ConcreteState,
        high_choices: bool,
    ) -> (u128, u16) {
        match value {
            ValueRef::Temp(temp) => *temps.get(temp).expect("temporary must be defined"),
            ValueRef::Imm { value, bits } => (u128::from(*value) & concrete_mask(*bits), *bits),
            ValueRef::WideImm { limbs, bits } => {
                let lo = u128::from(limbs.first().copied().unwrap_or(0));
                let hi = u128::from(limbs.get(1).copied().unwrap_or(0)) << 64;
                ((lo | hi) & concrete_mask(*bits), *bits)
            }
            ValueRef::Reg(reg) => {
                let value = inputs.get(&reg.id).map_or(0, |(value, _)| *value);
                (value & concrete_mask(reg.bits), reg.bits)
            }
            ValueRef::Choice(spec) => {
                let bits = spec.request.bits;
                let varies = high_choices && spec.request.kind == ChoiceKind::Unspecified;
                (if varies { concrete_mask(bits) } else { 0 }, bits)
            }
        }
    }

    /// Execute the eager recorder stream used by the integer flag tests with
    /// the generic machine profile. Only unspecified choices vary. Shift
    /// counts are asserted before evaluation so an invalid candidate hidden
    /// behind a non-lazy `Select` still fails the test.
    fn evaluate_integer_flags(
        recorder: &ActionRecorder,
        initial: ConcreteState,
        high_choices: bool,
    ) -> ConcreteState {
        let inputs = initial.clone();
        let mut outputs = initial;
        let mut temps = ConcreteTemps::new();
        for action in &recorder.actions {
            match action {
                SemanticAction::Choice { .. } => {}
                SemanticAction::BinOp {
                    dst,
                    op,
                    a,
                    b,
                    bits,
                } => {
                    let (lhs, lhs_bits) = concrete_value(a, &temps, &inputs, high_choices);
                    let (rhs, rhs_bits) = concrete_value(b, &temps, &inputs, high_choices);
                    assert_eq!(lhs_bits, *bits, "binop lhs width mismatch");
                    assert_eq!(rhs_bits, *bits, "binop rhs width mismatch");
                    let value = match op {
                        BinOp::Add => lhs.wrapping_add(rhs),
                        BinOp::Sub => lhs.wrapping_sub(rhs),
                        BinOp::And => lhs & rhs,
                        BinOp::Or => lhs | rhs,
                        BinOp::Xor => lhs ^ rhs,
                        BinOp::AndNot => lhs & !rhs,
                        BinOp::OrNot => lhs | !rhs,
                        BinOp::Xnor => !(lhs ^ rhs),
                        BinOp::Shl => {
                            assert!(rhs < u128::from(*bits), "authored shift-left overshift");
                            lhs << rhs
                        }
                        BinOp::LShr => {
                            assert!(rhs < u128::from(*bits), "authored logical-right overshift");
                            lhs >> rhs
                        }
                        other => panic!("unexpected integer-flag binop: {other:?}"),
                    } & concrete_mask(*bits);
                    temps.insert(*dst, (value, *bits));
                }
                SemanticAction::UnOp { dst, op, a, bits } => {
                    let (input, input_bits) = concrete_value(a, &temps, &inputs, high_choices);
                    assert_eq!(input_bits, *bits, "unop input width mismatch");
                    let input = input & concrete_mask(*bits);
                    let value = match op {
                        architectura_core::UnOp::Not => !input,
                        architectura_core::UnOp::Neg => 0u128.wrapping_sub(input),
                        architectura_core::UnOp::Popcnt => u128::from(input.count_ones()),
                        architectura_core::UnOp::Ctz => {
                            if input == 0 {
                                u128::from(*bits)
                            } else {
                                u128::from(input.trailing_zeros())
                            }
                        }
                        architectura_core::UnOp::Clz => {
                            if input == 0 {
                                u128::from(*bits)
                            } else {
                                u128::from(input.leading_zeros() - (128 - u32::from(*bits)))
                            }
                        }
                        other => panic!("unexpected integer-flag unop: {other:?}"),
                    } & concrete_mask(*bits);
                    temps.insert(*dst, (value, *bits));
                }
                SemanticAction::Compare { dst, op, a, b } => {
                    let (lhs, lhs_bits) = concrete_value(a, &temps, &inputs, high_choices);
                    let (rhs, rhs_bits) = concrete_value(b, &temps, &inputs, high_choices);
                    assert_eq!(lhs_bits, rhs_bits, "comparison width mismatch");
                    let value = match op {
                        CmpOp::Eq => lhs == rhs,
                        CmpOp::Ne => lhs != rhs,
                        CmpOp::ULt => lhs < rhs,
                        CmpOp::ULe => lhs <= rhs,
                        CmpOp::UGt => lhs > rhs,
                        CmpOp::UGe => lhs >= rhs,
                        CmpOp::SLt => {
                            concrete_signed(lhs, lhs_bits) < concrete_signed(rhs, rhs_bits)
                        }
                        CmpOp::SLe => {
                            concrete_signed(lhs, lhs_bits) <= concrete_signed(rhs, rhs_bits)
                        }
                        CmpOp::SGt => {
                            concrete_signed(lhs, lhs_bits) > concrete_signed(rhs, rhs_bits)
                        }
                        CmpOp::SGe => {
                            concrete_signed(lhs, lhs_bits) >= concrete_signed(rhs, rhs_bits)
                        }
                        other => panic!("unexpected integer-flag comparison: {other:?}"),
                    };
                    temps.insert(*dst, (u128::from(value), 1));
                }
                SemanticAction::Convert {
                    dst,
                    kind,
                    a,
                    to_bits,
                } => {
                    let (input, input_bits) = concrete_value(a, &temps, &inputs, high_choices);
                    let value = match kind {
                        crate::record::ConvertKind::Trunc | crate::record::ConvertKind::Zext => {
                            input
                        }
                        crate::record::ConvertKind::Sext => {
                            concrete_signed(input, input_bits) as u128
                        }
                    } & concrete_mask(*to_bits);
                    temps.insert(*dst, (value, *to_bits));
                }
                SemanticAction::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    let (cond, _) = concrete_value(cond, &temps, &inputs, high_choices);
                    let yes = concrete_value(if_true, &temps, &inputs, high_choices);
                    let no = concrete_value(if_false, &temps, &inputs, high_choices);
                    assert_eq!(yes.1, no.1, "select width mismatch");
                    temps.insert(*dst, if cond != 0 { yes } else { no });
                }
                SemanticAction::WriteReg { reg, value, .. } => {
                    let (value, _) = concrete_value(value, &temps, &inputs, high_choices);
                    outputs.insert(reg.id, (value & concrete_mask(reg.bits), reg.bits));
                }
                SemanticAction::WriteRegCond {
                    reg, value, cond, ..
                } => {
                    let (cond, _) = concrete_value(cond, &temps, &inputs, high_choices);
                    if cond != 0 {
                        let (value, _) = concrete_value(value, &temps, &inputs, high_choices);
                        outputs.insert(reg.id, (value & concrete_mask(reg.bits), reg.bits));
                    }
                }
                other => panic!("unexpected integer-flag action: {other:?}"),
            }
        }
        outputs
    }

    fn integer_flag_inputs(width: u16, regs: &[(u32, u128)]) -> ConcreteState {
        let mut state = ConcreteState::new();
        for &(cid, value) in regs {
            state.insert(
                RegisterId::physical(cid, regmap::ARCH),
                (value & concrete_mask(width), width),
            );
        }
        for (cid, value) in [
            (regmap::CF, 1),
            (regmap::OF, 0),
            (regmap::SF, 1),
            (regmap::ZF, 0),
            (regmap::AF, 1),
            (regmap::PF, 0),
        ] {
            state.insert(regmap::flag(cid).id, (value, 1));
        }
        state
    }

    fn concrete_gpr(state: &ConcreteState, cid: u32) -> u128 {
        state[&RegisterId::physical(cid, regmap::ARCH)].0
    }

    fn concrete_flag(state: &ConcreteState, cid: u32) -> u128 {
        state[&regmap::flag(cid).id].0
    }

    fn record_integer_program(
        mnemonic: &'static str,
        program: &'static SemProgram,
        width: u16,
        operand_cids: &[u32],
    ) -> ActionRecorder {
        let insn = MockInsn {
            ops: operand_cids.iter().map(|&cid| reg(cid, width)).collect(),
            width,
        };
        record(
            &insn,
            &SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
                .program(program),
        )
        .1
    }

    fn assert_defined_flag(
        low: &ConcreteState,
        high: &ConcreteState,
        cid: u32,
        expected: u128,
        context: &str,
    ) {
        assert_eq!(concrete_flag(low, cid), expected, "{context}, low choices");
        assert_eq!(
            concrete_flag(high, cid),
            expected,
            "{context}, high choices"
        );
    }

    fn assert_choice_flag(low: &ConcreteState, high: &ConcreteState, cid: u32, context: &str) {
        assert_eq!(concrete_flag(low, cid), 0, "{context}, low choice");
        assert_eq!(concrete_flag(high, cid), 1, "{context}, high choice");
    }

    /// `MUL r/m` and 1-operand `IMUL r/m` emit architectural `CF`/`OF`, and
    /// clobber `SF`/`ZF`/`AF`/`PF`, which the SDM leaves undefined for both.
    /// Only the clobber is asserted here — the four undefined flags are written
    /// a fresh `unspecified` choice each, so their values are not pinned.
    #[test]
    fn mul_imul_one_operand_write_carry_overflow() {
        let writes_profiled_flag = |rec: &ActionRecorder, cid| {
            rec.actions.iter().any(|action| matches!(
                action,
                SemanticAction::WriteRegCond { reg, .. } if reg.id == RegisterId::flag(cid, regmap::ARCH)
            ))
        };
        let insn = MockInsn {
            ops: vec![reg(regmap::RCX, 32)],
            width: 32,
        };
        let (_, mul) = record(
            &insn,
            &SemEntry::sem("MUL", Pattern::Nop, OpKind::None, Default::default()).program(&MUL),
        );
        assert!(
            wrote_flag(&mul, regmap::CF) && wrote_flag(&mul, regmap::OF),
            "MUL sets CF and OF"
        );
        for cid in [regmap::SF, regmap::ZF, regmap::AF, regmap::PF] {
            assert!(
                writes_profiled_flag(&mul, cid),
                "MUL materializes profiled flag cid {cid}"
            );
        }
        assert_eq!(
            mul.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { spec } if spec.request.kind == ChoiceKind::Unspecified))
                .count(),
            4,
            "MUL leaves SF/ZF/AF/PF as one fresh unspecified choice each"
        );
        assert!(
            has_cmp(&mul, CmpOp::Ne),
            "MUL tests the high half for a nonzero upper result"
        );
        assert!(
            mul.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideU,
                    ..
                }
            )),
            "MUL is an unsigned wide multiply"
        );

        let (_, imul) = record(
            &insn,
            &SemEntry::sem("IMUL", Pattern::Nop, OpKind::None, Default::default()).program(&IMUL),
        );
        assert!(
            wrote_flag(&imul, regmap::CF) && wrote_flag(&imul, regmap::OF),
            "1-op IMUL sets CF and OF"
        );
        for cid in [regmap::SF, regmap::ZF, regmap::AF, regmap::PF] {
            assert!(
                writes_profiled_flag(&imul, cid),
                "IMUL materializes profiled flag cid {cid}"
            );
        }
        assert_eq!(
            imul.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { spec } if spec.request.kind == ChoiceKind::Unspecified))
                .count(),
            4,
            "1-op IMUL leaves SF/ZF/AF/PF as one fresh unspecified choice each"
        );
        assert!(
            imul.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideS,
                    ..
                }
            )),
            "1-op IMUL is a signed wide multiply"
        );
        // The 1-operand form writes rDX:rAX (RAX=0, RDX=2).
        assert!(
            wrote_gpr(&imul, regmap::RAX) && wrote_gpr(&imul, regmap::RDX),
            "1-op IMUL targets rDX:rAX"
        );
    }

    /// 2-/3-operand `IMUL` now truncates the signed product into the *destination
    /// operand* and leaves `rAX`/`rDX` untouched (previously it clobbered them via
    /// the 1-operand `rDX:rAX` body), setting `CF`/`OF` on overflow.
    #[test]
    fn imul_multi_operand_truncates_into_destination() {
        // IMUL r32, r/m32 — dest = op0 = RBX (cid 3), source = op1 = RCX (cid 1).
        let two = MockInsn {
            ops: vec![reg(regmap::RBX, 32), reg(regmap::RCX, 32)],
            width: 32,
        };
        let (_, rec) = record(
            &two,
            &SemEntry::sem("IMUL", Pattern::Nop, OpKind::None, Default::default()).program(&IMUL),
        );
        assert!(
            wrote_gpr(&rec, regmap::RBX),
            "2-op IMUL writes the destination operand"
        );
        assert!(
            !wrote_gpr(&rec, regmap::RAX) && !wrote_gpr(&rec, regmap::RDX),
            "2-op IMUL must not touch rAX/rDX"
        );
        assert!(
            wrote_flag(&rec, regmap::CF) && wrote_flag(&rec, regmap::OF),
            "2-op IMUL sets CF/OF"
        );
        assert!(
            rec.actions.iter().any(|a| matches!(
                a,
                SemanticAction::BinOp {
                    op: BinOp::MulWideS,
                    ..
                }
            )),
            "signed wide multiply"
        );

        // IMUL r32, r/m32, imm8 — dest = op0 = RBX, sources = op1 (RCX) * op2 (imm).
        let three = MockInsn {
            ops: vec![reg(regmap::RBX, 32), reg(regmap::RCX, 32), immediate(7, 32)],
            width: 32,
        };
        let (_, rec3) = record(
            &three,
            &SemEntry::sem("IMUL", Pattern::Nop, OpKind::None, Default::default()).program(&IMUL),
        );
        assert!(
            wrote_gpr(&rec3, regmap::RBX),
            "3-op IMUL writes the destination operand"
        );
        assert!(
            !wrote_gpr(&rec3, regmap::RAX) && !wrote_gpr(&rec3, regmap::RDX),
            "3-op IMUL must not touch rAX/rDX"
        );
        assert!(
            wrote_flag(&rec3, regmap::CF) && wrote_flag(&rec3, regmap::OF),
            "3-op IMUL sets CF/OF"
        );
    }

    /// `BZHI` guards the `1 << N` mask against `N >= OperandSize` (so `DEST = SRC`
    /// instead of poison/0) and sets `CF = (N >= OperandSize)` explicitly instead
    /// of letting the `Logic` recipe clobber it to 0.
    #[test]
    fn bzhi_guards_index_and_sets_carry() {
        let insn = MockInsn {
            ops: vec![
                reg(regmap::RBX, 32),
                reg(regmap::RCX, 32),
                reg(regmap::RDX, 32),
            ],
            width: 32,
        };
        let bzhi = program_for("BZHI").expect("BZHI program is generated");
        let (_, rec) = record(
            &insn,
            &SemEntry::sem("BZHI", Pattern::Nop, OpKind::None, Default::default()).program(bzhi),
        );
        assert!(
            rec.actions
                .iter()
                .any(|a| matches!(a, SemanticAction::Select { .. })),
            "BZHI selects an all-ones mask when N >= width"
        );
        assert!(
            has_cmp(&rec, CmpOp::ULt) && has_cmp(&rec, CmpOp::UGe),
            "BZHI compares N against the operand size"
        );
        assert!(
            last_flag_is_temp(&rec, regmap::CF),
            "BZHI CF = (N >= OperandSize), overriding Logic's CF=0"
        );
        assert!(
            wrote_flag(&rec, regmap::ZF) && wrote_flag(&rec, regmap::SF),
            "BZHI keeps ZF/SF from the result"
        );
    }

    /// `BLSI`/`BLSR`/`BLSMSK` override the `Logic` recipe's hardcoded `CF = 0` with
    /// a data-dependent carry: `BLSI` CF = (SRC != 0), `BLSR`/`BLSMSK` CF = (SRC == 0).
    #[test]
    fn bmi_bls_family_overrides_carry() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RBX, 32), reg(regmap::RCX, 32)],
            width: 32,
        };
        for (mn, want) in [
            ("BLSI", CmpOp::Ne),
            ("BLSR", CmpOp::Eq),
            ("BLSMSK", CmpOp::Eq),
        ] {
            let prog = program_for(mn).expect("BLS program is generated");
            let (_, rec) = record(
                &insn,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            assert!(
                has_cmp(&rec, want),
                "{mn} derives CF from a compare against 0"
            );
            assert!(
                last_flag_is_temp(&rec, regmap::CF),
                "{mn} CF is data-dependent, not a hardcoded 0"
            );
        }
    }

    /// `CWD`/`CDQ`/`CQO` sign-extend `RAX→RDX`, and `CBW`/`CWDE`/`CDQE` sign-extend
    /// the accumulator in place, both at the width keyed off the mnemonic — not
    /// `operand_width()`, which is the 64-bit fallback for these zero-operand forms.
    #[test]
    fn convert_sign_extend_uses_fixed_widths() {
        use crate::record::ConvertKind;
        // Implicit-operand forms: the MockInsn width is irrelevant (Lit widths).
        let none = MockInsn {
            ops: vec![],
            width: 64,
        };
        let ashr_bits = |rec: &ActionRecorder| {
            rec.actions.iter().find_map(|a| match a {
                SemanticAction::BinOp {
                    op: BinOp::AShr,
                    bits,
                    ..
                } => Some(*bits),
                _ => None,
            })
        };
        for (mn, w) in [("CWD", 16u16), ("CDQ", 32), ("CQO", 64)] {
            let prog = program_for(mn).expect("sign-extend program is generated");
            let (_, rec) = record(
                &none,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            assert_eq!(
                ashr_bits(&rec),
                Some(w),
                "{mn}: sign-fill AShr at the mnemonic width"
            );
            assert!(
                rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::RDX && reg.id.role == RegisterRole::Physical && reg.bits == w)),
                "{mn}: writes RDX at width {w}"
            );
        }
        let sext_bits = |rec: &ActionRecorder| {
            rec.actions.iter().find_map(|a| match a {
                SemanticAction::Convert {
                    kind: ConvertKind::Sext,
                    to_bits,
                    ..
                } => Some(*to_bits),
                _ => None,
            })
        };
        for (mn, w) in [("CBW", 16u16), ("CWDE", 32), ("CDQE", 64)] {
            let prog = program_for(mn).expect("sign-extend program is generated");
            let (_, rec) = record(
                &none,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            assert_eq!(
                sext_bits(&rec),
                Some(w),
                "{mn}: sign-extends the accumulator to width {w}"
            );
            assert!(
                rec.actions.iter().any(|a| matches!(a, SemanticAction::WriteReg { reg, .. }
                    if reg.id.cid == regmap::RAX && reg.id.role == RegisterRole::Physical && reg.bits == w)),
                "{mn}: writes RAX at width {w}"
            );
        }
    }

    /// Scalar shifts explicitly write every affected/undefined status flag.  Each
    /// write is selected against the old flag for count zero; AF and count>1 OF
    /// are produced-value choices rather than stale preservation.
    #[test]
    fn shifts_emit_guarded_status_flags() {
        let n_selects = |rec: &ActionRecorder| {
            rec.actions
                .iter()
                .filter(|a| matches!(a, SemanticAction::Select { .. }))
                .count()
        };
        for (mn, prog, op, w) in [
            ("SHL", program_for("SHL").unwrap(), BinOp::Shl, 32u16),
            ("SAL", program_for("SAL").unwrap(), BinOp::Shl, 64),
            ("SHR", program_for("SHR").unwrap(), BinOp::LShr, 32),
            ("SAR", program_for("SAR").unwrap(), BinOp::AShr, 64),
        ] {
            let insn = MockInsn {
                ops: vec![reg(regmap::RCX, w), immediate(1, 8)],
                width: w,
            };
            let (_, rec) = record(
                &insn,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            assert!(
                rec.actions
                    .iter()
                    .any(|a| matches!(a, SemanticAction::BinOp { op: got, .. } if *got == op)),
                "{mn}: computes the shift result"
            );
            assert!(wrote_gpr(&rec, regmap::RCX), "{mn}: writes the destination");
            for cid in [
                regmap::CF,
                regmap::OF,
                regmap::SF,
                regmap::ZF,
                regmap::AF,
                regmap::PF,
            ] {
                assert!(wrote_flag(&rec, cid), "{mn}: writes flag cid {cid}");
            }
            assert!(
                rec.actions
                    .iter()
                    .filter(|a| matches!(a, SemanticAction::Choice { .. }))
                    .count()
                    >= 2,
                "{mn}: represents undefined flags with choices"
            );
            assert!(
                n_selects(&rec) >= 6,
                "{mn}: guards each flag write on count != 0"
            );
            assert!(
                has_cmp(&rec, CmpOp::Ne),
                "{mn}: computes the count != 0 guard"
            );
        }
    }

    /// BMI2 shifts and RORX use only the low log2(width) count bits and leave
    /// every status flag unchanged.
    #[test]
    fn bmi2_shifts_mask_count_without_flags() {
        for (mn, op) in [
            ("SHLX", BinOp::Shl),
            ("SHRX", BinOp::LShr),
            ("SARX", BinOp::AShr),
            ("RORX", BinOp::Ror),
        ] {
            // The program is now generated from semantics/x86/bmi2_shift.asem and
            // resolved through the dispatch override.
            let prog = program_for(mn).expect("bmi2 shift program is generated");
            let insn = MockInsn {
                ops: vec![reg(regmap::RAX, 64), reg(regmap::RBX, 64), immediate(64, 8)],
                width: 64,
            };
            let (_, rec) = record(
                &insn,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            let and_pos = rec
                .actions
                .iter()
                .position(|a| matches!(a, SemanticAction::BinOp { op: BinOp::And, .. }))
                .expect("count is masked");
            let shift_pos = rec
                .actions
                .iter()
                .position(|a| matches!(a, SemanticAction::BinOp { op: got, .. } if *got == op))
                .expect("result operation is emitted");
            assert!(and_pos < shift_pos, "{mn}: masks before shifting/rotating");
            assert!(wrote_gpr(&rec, regmap::RAX), "{mn}: writes destination");
            for cid in [
                regmap::CF,
                regmap::OF,
                regmap::SF,
                regmap::ZF,
                regmap::AF,
                regmap::PF,
            ] {
                assert!(
                    !wrote_flag(&rec, cid),
                    "{mn}: must not write flag cid {cid}"
                );
            }
            assert!(std::ptr::eq(program_for(mn).unwrap(), prog));
        }
    }

    /// A register index on a memory BT-family operand selects an adjacent
    /// operand-sized word instead of being collapsed into the base word.
    #[test]
    fn bit_test_memory_register_index_derives_word_address() {
        for (mn, prog, modifies) in [
            ("BT", &BT, false),
            ("BTS", &BTS, true),
            ("BTR", &BTR, true),
            ("BTC", &BTC, true),
        ] {
            let insn = MockInsn {
                ops: vec![
                    OperandView::Memory(architectura_core::MemoryView::base(
                        RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64),
                        64,
                    )),
                    reg(regmap::RCX, 64),
                ],
                width: 64,
            };
            let (_, rec) = record(
                &insn,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(prog),
            );
            assert!(
                rec.actions.iter().any(|a| matches!(
                    a,
                    SemanticAction::BinOp {
                        op: BinOp::AShr,
                        bits: 64,
                        ..
                    }
                )),
                "{mn}: signed index selects the operand-sized word"
            );
            assert!(
                rec.actions.iter().any(|a| matches!(
                    a,
                    SemanticAction::BinOp {
                        op: BinOp::Add,
                        bits: 64,
                        ..
                    }
                )),
                "{mn}: derived byte offset is added to the effective address"
            );

            let load_addr = rec
                .actions
                .iter()
                .find_map(|a| match a {
                    SemanticAction::Load { addr, request, .. } if request.data_width_bits == 64 => {
                        Some(addr)
                    }
                    _ => None,
                })
                .expect("derived-address load");
            let store_addr = rec.actions.iter().find_map(|a| match a {
                SemanticAction::Store { addr, .. } => Some(addr),
                _ => None,
            });
            assert_eq!(store_addr.is_some(), modifies, "{mn}: write-back shape");
            if let Some(addr) = store_addr {
                assert_eq!(addr, load_addr, "{mn}: stores to the selected word");
            }
            assert!(wrote_flag(&rec, regmap::CF), "{mn}: writes CF");
            for cid in [regmap::OF, regmap::SF, regmap::AF, regmap::PF] {
                assert!(
                    wrote_flag(&rec, cid),
                    "{mn}: materializes undefined flag cid {cid}"
                );
            }
            assert_eq!(
                rec.actions
                    .iter()
                    .filter(|action| matches!(action, SemanticAction::Choice { spec }
                        if spec.request.kind == ChoiceKind::Unspecified))
                    .count(),
                5,
                "{mn}: one independent choice per potentially undefined flag"
            );
        }
    }

    #[test]
    fn bit_test_register_forms_choose_every_undefined_flag() {
        for (mnemonic, program) in [("BT", &BT), ("BTS", &BTS), ("BTR", &BTR), ("BTC", &BTC)] {
            let recorder =
                record_integer_program(mnemonic, program, 64, &[regmap::RAX, regmap::RBX]);
            let initial = integer_flag_inputs(64, &[(regmap::RAX, 1 << 3), (regmap::RBX, 3)]);
            let low = evaluate_integer_flags(&recorder, initial.clone(), false);
            let high = evaluate_integer_flags(&recorder, initial, true);
            assert_defined_flag(&low, &high, regmap::CF, 1, mnemonic);
            // ZF is unaffected by the BT family.
            assert_defined_flag(&low, &high, regmap::ZF, 0, mnemonic);
            for cid in [regmap::OF, regmap::SF, regmap::AF, regmap::PF] {
                assert_choice_flag(&low, &high, cid, mnemonic);
            }
        }
    }

    /// `TZCNT`/`LZCNT` emit their two defined flags (`CF=(src==0)`, `ZF=(dst==0)`)
    /// and leave OF/SF/PF/AF undefined; `POPCNT` sets `ZF=(src==0)` and CLEARS
    /// CF/OF/SF/AF/PF. All three previously emitted no flags (`F::None`).
    #[test]
    fn bitcount_emits_defined_flags() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 32), reg(regmap::RBX, 32)],
            width: 32,
        };
        let run = |mn: &'static str, p: &'static SemProgram| {
            record(
                &insn,
                &SemEntry::sem(mn, Pattern::Nop, OpKind::None, Default::default()).program(p),
            )
            .1
        };

        let tz = run("TZCNT", program_for("TZCNT").expect("TZCNT is generated"));
        assert!(
            tz.actions.iter().any(|a| matches!(
                a,
                SemanticAction::UnOp {
                    op: architectura_core::UnOp::Ctz,
                    ..
                }
            )),
            "TZCNT counts trailing zeros"
        );
        assert!(wrote_gpr(&tz, regmap::RAX), "TZCNT writes the destination");
        assert!(
            wrote_flag(&tz, regmap::CF) && wrote_flag(&tz, regmap::ZF),
            "TZCNT sets CF and ZF"
        );
        for cid in [regmap::OF, regmap::SF, regmap::PF, regmap::AF] {
            assert!(
                wrote_flag(&tz, cid),
                "TZCNT materializes undefined flag cid {cid} as a choice"
            );
        }
        assert_eq!(
            tz.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { spec }
                    if spec.request.kind == ChoiceKind::Unspecified))
                .count(),
            4,
            "TZCNT has one independent choice per undefined flag"
        );

        let lz = run("LZCNT", program_for("LZCNT").expect("LZCNT is generated"));
        assert!(
            lz.actions.iter().any(|a| matches!(
                a,
                SemanticAction::UnOp {
                    op: architectura_core::UnOp::Clz,
                    ..
                }
            )),
            "LZCNT counts leading zeros"
        );
        assert!(
            wrote_flag(&lz, regmap::CF) && wrote_flag(&lz, regmap::ZF),
            "LZCNT sets CF and ZF"
        );
        assert!(
            wrote_flag(&lz, regmap::OF),
            "LZCNT materializes undefined OF"
        );
        assert_eq!(
            lz.actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { spec }
                    if spec.request.kind == ChoiceKind::Unspecified))
                .count(),
            4,
            "LZCNT has one independent choice per undefined flag"
        );

        let pc = run(
            "POPCNT",
            program_for("POPCNT").expect("POPCNT is generated"),
        );
        assert!(
            pc.actions.iter().any(|a| matches!(
                a,
                SemanticAction::UnOp {
                    op: architectura_core::UnOp::Popcnt,
                    ..
                }
            )),
            "POPCNT counts set bits"
        );
        for cid in [
            regmap::ZF,
            regmap::CF,
            regmap::OF,
            regmap::SF,
            regmap::AF,
            regmap::PF,
        ] {
            assert!(wrote_flag(&pc, cid), "POPCNT writes flag cid {cid}");
        }
    }

    /// BSF/BSR have one defined flag (ZF). The destination is preserved for
    /// zero input; the five other arithmetic flags remain independent choices.
    #[test]
    fn bsf_bsr_preserve_zero_destination_and_unspecified_flags() {
        for mnemonic in ["BSF", "BSR"] {
            let program = program_for(mnemonic).expect("BSF/BSR are generated");
            let recorder =
                record_integer_program(mnemonic, program, 32, &[regmap::RAX, regmap::RBX]);
            assert_eq!(
                recorder
                    .actions
                    .iter()
                    .filter(|action| matches!(
                        action,
                        SemanticAction::Choice { spec }
                            if spec.request.kind == ChoiceKind::Unspecified
                    ))
                    .count(),
                5,
                "{mnemonic}: five undefined flags"
            );

            let zero = integer_flag_inputs(32, &[(regmap::RAX, 0xdead_beef), (regmap::RBX, 0)]);
            let zero_low = evaluate_integer_flags(&recorder, zero.clone(), false);
            let zero_high = evaluate_integer_flags(&recorder, zero, true);
            assert_eq!(concrete_gpr(&zero_low, regmap::RAX), 0xdead_beef);
            assert_eq!(concrete_gpr(&zero_high, regmap::RAX), 0xdead_beef);
            assert_defined_flag(&zero_low, &zero_high, regmap::ZF, 1, mnemonic);
            for cid in [regmap::CF, regmap::OF, regmap::SF, regmap::AF, regmap::PF] {
                assert_choice_flag(&zero_low, &zero_high, cid, mnemonic);
            }

            let source = 1u128 << 8;
            let nonzero =
                integer_flag_inputs(32, &[(regmap::RAX, 0xdead_beef), (regmap::RBX, source)]);
            let nonzero_low = evaluate_integer_flags(&recorder, nonzero.clone(), false);
            let nonzero_high = evaluate_integer_flags(&recorder, nonzero, true);
            assert_eq!(concrete_gpr(&nonzero_low, regmap::RAX), 8);
            assert_eq!(concrete_gpr(&nonzero_high, regmap::RAX), 8);
            assert_defined_flag(&nonzero_low, &nonzero_high, regmap::ZF, 0, mnemonic);
            for cid in [regmap::CF, regmap::OF, regmap::SF, regmap::AF, regmap::PF] {
                assert_choice_flag(&nonzero_low, &nonzero_high, cid, mnemonic);
            }
        }
    }

    #[test]
    fn ordinary_logic_materializes_unspecified_auxiliary_carry() {
        let insn = MockInsn {
            ops: vec![reg(regmap::RAX, 32), reg(regmap::RBX, 32)],
            width: 32,
        };
        let (_, recorder) = record(
            &insn,
            &SemEntry::sem(
                "AND",
                Pattern::BinaryRmw,
                OpKind::Bin(BinOp::And),
                architectura_core::FlagBehavior::Logic,
            ),
        );
        assert_eq!(
            recorder
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::Choice { spec } if spec.request.kind == ChoiceKind::Unspecified))
                .count(),
            1,
            "ordinary logic has exactly one undefined status flag"
        );

        let initial = integer_flag_inputs(32, &[(regmap::RAX, 0xf0f0), (regmap::RBX, 0x0ff0)]);
        let low = evaluate_integer_flags(&recorder, initial.clone(), false);
        let high = evaluate_integer_flags(&recorder, initial, true);
        assert_eq!(concrete_gpr(&low, regmap::RAX), 0x00f0);
        assert_eq!(concrete_gpr(&high, regmap::RAX), 0x00f0);
        assert_defined_flag(&low, &high, regmap::CF, 0, "AND");
        assert_defined_flag(&low, &high, regmap::OF, 0, "AND");
        assert_defined_flag(&low, &high, regmap::SF, 0, "AND");
        assert_defined_flag(&low, &high, regmap::ZF, 0, "AND");
        assert_defined_flag(&low, &high, regmap::PF, 1, "AND");
        assert_choice_flag(&low, &high, regmap::AF, "AND");
    }

    /// Intel SDM Vol. 2A BMI1 flag tables: ANDN and the BLS* instructions do
    /// not use the ordinary logic recipe for PF/AF.  Execute both low-choice and
    /// high-choice interpretations to prove only the architecturally undefined
    /// flags vary.
    #[test]
    fn bmi1_values_and_flags_match_intel_reference() {
        for width in [32u16, 64] {
            let mask = concrete_mask(width);
            let values = [
                0,
                1,
                2,
                1u128 << (width - 1),
                mask - 1,
                mask,
                0xA5A5_5A5A_A5A5_5A5Au128 & mask,
            ];

            let andn = record_integer_program(
                "ANDN",
                program_for("ANDN").expect("ANDN is generated"),
                width,
                &[regmap::RAX, regmap::RBX, regmap::RCX],
            );
            for (index, &src1) in values.iter().enumerate() {
                let src2 = values[(index + 3) % values.len()];
                let initial = integer_flag_inputs(
                    width,
                    &[
                        (regmap::RAX, 0xDEAD),
                        (regmap::RBX, src1),
                        (regmap::RCX, src2),
                    ],
                );
                let low = evaluate_integer_flags(&andn, initial.clone(), false);
                let high = evaluate_integer_flags(&andn, initial, true);
                let expected = (!src1 & src2) & mask;
                assert_eq!(concrete_gpr(&low, regmap::RAX), expected);
                assert_eq!(concrete_gpr(&high, regmap::RAX), expected);
                let context = format!("ANDN width={width} src1={src1:#x} src2={src2:#x}");
                assert_defined_flag(&low, &high, regmap::CF, 0, &context);
                assert_defined_flag(&low, &high, regmap::OF, 0, &context);
                assert_defined_flag(&low, &high, regmap::ZF, u128::from(expected == 0), &context);
                assert_defined_flag(
                    &low,
                    &high,
                    regmap::SF,
                    (expected >> (width - 1)) & 1,
                    &context,
                );
                assert_choice_flag(&low, &high, regmap::AF, &context);
                assert_choice_flag(&low, &high, regmap::PF, &context);
            }

            for mnemonic in ["BLSI", "BLSR", "BLSMSK"] {
                let program = program_for(mnemonic).expect("BLS program is generated");
                let recorder =
                    record_integer_program(mnemonic, program, width, &[regmap::RAX, regmap::RBX]);
                for &src in &values {
                    let initial =
                        integer_flag_inputs(width, &[(regmap::RAX, 0xDEAD), (regmap::RBX, src)]);
                    let low = evaluate_integer_flags(&recorder, initial.clone(), false);
                    let high = evaluate_integer_flags(&recorder, initial, true);
                    let src_minus_one = src.wrapping_sub(1) & mask;
                    let expected = match mnemonic {
                        "BLSI" => src & 0u128.wrapping_sub(src) & mask,
                        "BLSR" => src & src_minus_one,
                        "BLSMSK" => src ^ src_minus_one,
                        _ => unreachable!(),
                    };
                    assert_eq!(concrete_gpr(&low, regmap::RAX), expected);
                    assert_eq!(concrete_gpr(&high, regmap::RAX), expected);
                    let context = format!("{mnemonic} width={width} src={src:#x}");
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::CF,
                        u128::from(if mnemonic == "BLSI" {
                            src != 0
                        } else {
                            src == 0
                        }),
                        &context,
                    );
                    assert_defined_flag(&low, &high, regmap::OF, 0, &context);
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::ZF,
                        u128::from(if mnemonic == "BLSMSK" {
                            false
                        } else {
                            expected == 0
                        }),
                        &context,
                    );
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::SF,
                        (expected >> (width - 1)) & 1,
                        &context,
                    );
                    assert_choice_flag(&low, &high, regmap::AF, &context);
                    assert_choice_flag(&low, &high, regmap::PF, &context);
                }
            }
        }
    }

    /// BEXTR bounds START/LEN before authoring shifts.  The concrete evaluator
    /// eagerly checks every shift, including unselected candidates, while the
    /// result/defined flags are compared with the Intel pseudocode.
    #[test]
    fn bextr_is_total_and_matches_intel_reference() {
        for width in [32u16, 64] {
            let mask = concrete_mask(width);
            let bextr = program_for("BEXTR").expect("BEXTR program is generated");
            let recorder = record_integer_program(
                "BEXTR",
                bextr,
                width,
                &[regmap::RAX, regmap::RBX, regmap::RCX],
            );
            let starts = [0u16, 1, width - 1, width, width + 1, 0xff];
            let lengths = [0u16, 1, width - 1, width, width + 1, 0xff];
            for src in [mask, 0xD6A5_09F0_C33C_5AA5u128 & mask] {
                for start in starts {
                    for len in lengths {
                        let control = u128::from(start) | (u128::from(len) << 8);
                        let initial = integer_flag_inputs(
                            width,
                            &[
                                (regmap::RAX, 0xDEAD),
                                (regmap::RBX, src),
                                (regmap::RCX, control),
                            ],
                        );
                        let low = evaluate_integer_flags(&recorder, initial.clone(), false);
                        let high = evaluate_integer_flags(&recorder, initial, true);
                        let available = if start >= width {
                            0
                        } else {
                            len.min(width - start)
                        };
                        let field_mask = if available == 0 {
                            0
                        } else {
                            concrete_mask(available)
                        };
                        let expected = if start >= width {
                            0
                        } else {
                            (src >> start) & field_mask
                        };
                        assert_eq!(concrete_gpr(&low, regmap::RAX), expected);
                        assert_eq!(concrete_gpr(&high, regmap::RAX), expected);
                        let context =
                            format!("BEXTR width={width} src={src:#x} start={start} len={len}");
                        assert_defined_flag(&low, &high, regmap::CF, 0, &context);
                        assert_defined_flag(&low, &high, regmap::OF, 0, &context);
                        assert_defined_flag(
                            &low,
                            &high,
                            regmap::ZF,
                            u128::from(expected == 0),
                            &context,
                        );
                        for cid in [regmap::AF, regmap::SF, regmap::PF] {
                            assert_choice_flag(&low, &high, cid, &context);
                        }
                    }
                }
            }
        }
    }

    /// Intel's count instructions define source-sensitive CF/ZF and either
    /// clear or explicitly undefine every other arithmetic flag.
    #[test]
    fn scalar_counts_match_intel_reference_across_widths() {
        for width in [16u16, 32, 64] {
            let mask = concrete_mask(width);
            let values = [
                0,
                1,
                2,
                1u128 << (width - 1),
                mask,
                0xA5A5_5A5A_A5A5_5A5Au128 & mask,
            ];
            for mnemonic in ["TZCNT", "LZCNT", "POPCNT"] {
                let program = program_for(mnemonic).expect("scalar count is generated");
                let recorder =
                    record_integer_program(mnemonic, program, width, &[regmap::RAX, regmap::RBX]);
                for &src in &values {
                    let initial =
                        integer_flag_inputs(width, &[(regmap::RAX, 0xDEAD), (regmap::RBX, src)]);
                    let low = evaluate_integer_flags(&recorder, initial.clone(), false);
                    let high = evaluate_integer_flags(&recorder, initial, true);
                    let expected = match mnemonic {
                        "TZCNT" => {
                            if src == 0 {
                                u128::from(width)
                            } else {
                                u128::from(src.trailing_zeros())
                            }
                        }
                        "LZCNT" => {
                            if src == 0 {
                                u128::from(width)
                            } else {
                                u128::from(src.leading_zeros() - (128 - u32::from(width)))
                            }
                        }
                        "POPCNT" => u128::from(src.count_ones()),
                        _ => unreachable!(),
                    };
                    assert_eq!(concrete_gpr(&low, regmap::RAX), expected);
                    assert_eq!(concrete_gpr(&high, regmap::RAX), expected);
                    let context = format!("{mnemonic} width={width} src={src:#x}");
                    if mnemonic == "POPCNT" {
                        assert_defined_flag(
                            &low,
                            &high,
                            regmap::ZF,
                            u128::from(src == 0),
                            &context,
                        );
                        for cid in [regmap::CF, regmap::OF, regmap::SF, regmap::AF, regmap::PF] {
                            assert_defined_flag(&low, &high, cid, 0, &context);
                        }
                    } else {
                        assert_defined_flag(
                            &low,
                            &high,
                            regmap::CF,
                            u128::from(src == 0),
                            &context,
                        );
                        // ZF is based on a zero count result, not a zero source.
                        assert_defined_flag(
                            &low,
                            &high,
                            regmap::ZF,
                            u128::from(expected == 0),
                            &context,
                        );
                        for cid in [regmap::OF, regmap::SF, regmap::PF, regmap::AF] {
                            assert_choice_flag(&low, &high, cid, &context);
                        }
                    }
                }
            }
        }
    }

    /// ADCX/ADOX carry is the OR of the carry from `dst + src` and the carry
    /// from adding the selected input flag.  Cases where the wrapped result
    /// equals the original destination catch the old `result < dst` shortcut.
    #[test]
    fn adx_matches_two_stage_unsigned_addition() {
        for width in [32u16, 64] {
            let mask = concrete_mask(width);
            let cases = [
                (0, mask, 1),
                (5, mask, 1),
                (mask, 0, 1),
                (mask, mask, 1),
                (1, 2, 0),
                (mask, 1, 0),
            ];
            for (mnemonic, target) in [("ADCX", regmap::CF), ("ADOX", regmap::OF)] {
                let program = program_for(mnemonic).expect("ADX program is generated");
                let recorder =
                    record_integer_program(mnemonic, program, width, &[regmap::RAX, regmap::RBX]);
                for (dst, src, carry_in) in cases {
                    let mut initial =
                        integer_flag_inputs(width, &[(regmap::RAX, dst), (regmap::RBX, src)]);
                    initial.insert(regmap::flag(target).id, (carry_in, 1));
                    let before = initial.clone();
                    let output = evaluate_integer_flags(&recorder, initial, false);
                    let full = dst + src + carry_in;
                    let expected = full & mask;
                    let carry_out = (full >> width) & 1;
                    assert_eq!(concrete_gpr(&output, regmap::RAX), expected);
                    assert_eq!(concrete_flag(&output, target), carry_out);
                    for cid in [
                        regmap::CF,
                        regmap::OF,
                        regmap::SF,
                        regmap::ZF,
                        regmap::AF,
                        regmap::PF,
                    ] {
                        if cid != target {
                            assert_eq!(
                                concrete_flag(&output, cid),
                                concrete_flag(&before, cid),
                                "{mnemonic} modified unrelated flag {cid}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// AMD APM Vol. 3 defines each TBM instruction as ADD/SUB followed by a
    /// logic pseudo-op: CF comes from the first operation, SF/ZF/PF/OF from the
    /// second, and AF is undefined.
    #[test]
    fn tbm_values_and_flags_match_amd_pseudoinstructions() {
        let specs = [
            ("BLCFILL", true),
            ("BLCI", true),
            ("BLCIC", true),
            ("BLCMSK", true),
            ("BLCS", true),
            ("BLSFILL", false),
            ("BLSIC", false),
            ("T1MSKC", true),
            ("TZMSK", false),
        ];
        for width in [32u16, 64] {
            let mask = concrete_mask(width);
            let values = [
                0,
                1,
                2,
                1u128 << (width - 1),
                mask - 1,
                mask,
                0xA5A5_5A5A_A5A5_5A5Au128 & mask,
            ];
            for (mnemonic, uses_add) in specs {
                let program = program_for(mnemonic).expect("TBM program is generated");
                let recorder =
                    record_integer_program(mnemonic, program, width, &[regmap::RAX, regmap::RBX]);
                for &src in &values {
                    let initial =
                        integer_flag_inputs(width, &[(regmap::RAX, 0xDEAD), (regmap::RBX, src)]);
                    let low = evaluate_integer_flags(&recorder, initial.clone(), false);
                    let high = evaluate_integer_flags(&recorder, initial, true);
                    let plus = src.wrapping_add(1) & mask;
                    let minus = src.wrapping_sub(1) & mask;
                    let expected = match mnemonic {
                        "BLCFILL" => src & plus,
                        "BLCI" => src | (!plus & mask),
                        "BLCIC" => (!src & mask) & plus,
                        "BLCMSK" => src ^ plus,
                        "BLCS" => src | plus,
                        "BLSFILL" => src | minus,
                        "BLSIC" => (!src & mask) | minus,
                        "T1MSKC" => (!src & mask) | plus,
                        "TZMSK" => (!src & mask) & minus,
                        _ => unreachable!(),
                    } & mask;
                    assert_eq!(concrete_gpr(&low, regmap::RAX), expected);
                    assert_eq!(concrete_gpr(&high, regmap::RAX), expected);
                    let context = format!("{mnemonic} width={width} src={src:#x}");
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::CF,
                        u128::from(if uses_add { src == mask } else { src == 0 }),
                        &context,
                    );
                    assert_defined_flag(&low, &high, regmap::OF, 0, &context);
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::SF,
                        (expected >> (width - 1)) & 1,
                        &context,
                    );
                    assert_defined_flag(
                        &low,
                        &high,
                        regmap::ZF,
                        u128::from(expected == 0),
                        &context,
                    );
                    // AMD marks both AF and PF undefined for the TBM family
                    // (APM Vol. 3), so each is a fresh `unspecified` choice
                    // rather than a result-derived parity bit.
                    assert_choice_flag(&low, &high, regmap::PF, &context);
                    assert_choice_flag(&low, &high, regmap::AF, &context);
                }
            }
        }
    }
}
