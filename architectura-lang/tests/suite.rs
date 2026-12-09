//! Every integration test of `archsem-lang`, built as one test binary.
//!
//! By default Cargo builds each `tests/*.rs` file as its own executable, links
//! the crate and all of its dependencies (the generated instruction tables
//! included) into every one, and runs the executables one after another.
//! `Cargo.toml` turns `autotests` off and builds this file instead. Each test
//! file is a module of it, so the crate's tests link once and run in parallel
//! with each other.
//!
//! When you add a file under `tests/`, add a `#[path]` module for it below (or,
//! if it must run in its own process, a `[[test]]` target in `Cargo.toml`).
//! `every_test_file_is_built` fails when a file is in neither place.
//!
//! To run the tests of one file: `cargo test -p archsem-lang --test suite -- <file>::`.

// Several test files load the same helper file (for example a shared
// fixture or harness) as their own private module, as they did when each file
// was a separate crate.
#![allow(clippy::duplicate_mod)]

mod common;

#[path = "support/x86_parity.rs"]
mod x86_parity;

#[path = "amx_tile_parity.rs"]
mod amx_tile_parity;
#[path = "andn_parity.rs"]
mod andn_parity;
#[path = "architectural_extensions.rs"]
mod architectural_extensions;
#[path = "arm64_clrex.rs"]
mod arm64_clrex;
#[path = "arm64_dot_product.rs"]
mod arm64_dot_product;
#[path = "arm64_fp_compare.rs"]
mod arm64_fp_compare;
#[path = "arm64_fp_js_convert.rs"]
mod arm64_fp_js_convert;
#[path = "arm64_fp_mask_compare.rs"]
mod arm64_fp_mask_compare;
#[path = "arm64_fp_minmax.rs"]
mod arm64_fp_minmax;
#[path = "arm64_fp_minmax_reduce.rs"]
mod arm64_fp_minmax_reduce;
#[path = "arm64_fp_range_round.rs"]
mod arm64_fp_range_round;
#[path = "arm64_fp_reciprocal.rs"]
mod arm64_fp_reciprocal;
#[path = "arm64_fp_round.rs"]
mod arm64_fp_round;
#[path = "arm64_fp_sign.rs"]
mod arm64_fp_sign;
#[path = "arm64_gap_parity.rs"]
mod arm64_gap_parity;
#[path = "arm64_rcpc_pair.rs"]
mod arm64_rcpc_pair;
#[path = "arm64_stlr_overlap.rs"]
mod arm64_stlr_overlap;
#[path = "arm64_sve_predicate.rs"]
mod arm64_sve_predicate;
#[path = "arm64_undefined.rs"]
mod arm64_undefined;
#[path = "asem_surface.rs"]
mod asem_surface;
#[path = "asem_surface_kinds.rs"]
mod asem_surface_kinds;
#[path = "asem_surface_x86.rs"]
mod asem_surface_x86;
#[path = "asemc_package.rs"]
mod asemc_package;
#[path = "atomic_alu_parity.rs"]
mod atomic_alu_parity;
#[path = "atomic_bitops_parity.rs"]
mod atomic_bitops_parity;
#[path = "atomic_carry_parity.rs"]
mod atomic_carry_parity;
#[path = "atomic_compare_exchange_parity.rs"]
mod atomic_compare_exchange_parity;
#[path = "atomic_compare_exchange_wide_parity.rs"]
mod atomic_compare_exchange_wide_parity;
#[path = "atomic_rmw_mem_parity.rs"]
mod atomic_rmw_mem_parity;
#[path = "atomic_xchg_parity.rs"]
mod atomic_xchg_parity;
#[path = "avx512_blend_broadcast_parity.rs"]
mod avx512_blend_broadcast_parity;
#[path = "avx512_conflict_broadcast_parity.rs"]
mod avx512_conflict_broadcast_parity;
#[path = "avx512_fp_special_parity.rs"]
mod avx512_fp_special_parity;
#[path = "avx_128_insert_extract_parity.rs"]
mod avx_128_insert_extract_parity;
#[path = "avx_align_parity.rs"]
mod avx_align_parity;
#[path = "avx_bit_permute_parity.rs"]
mod avx_bit_permute_parity;
#[path = "avx_compress_expand_parity.rs"]
mod avx_compress_expand_parity;
#[path = "avx_extend_parity.rs"]
mod avx_extend_parity;
#[path = "avx_fixed_shifts_parity.rs"]
mod avx_fixed_shifts_parity;
#[path = "avx_fma4_parity.rs"]
mod avx_fma4_parity;
#[path = "avx_fma_parity.rs"]
mod avx_fma_parity;
#[path = "avx_ifma_parity.rs"]
mod avx_ifma_parity;
#[path = "avx_int_basic_parity.rs"]
mod avx_int_basic_parity;
#[path = "avx_int_minmax_compare_parity.rs"]
mod avx_int_minmax_compare_parity;
#[path = "avx_int_sat_parity.rs"]
mod avx_int_sat_parity;
#[path = "avx_legacy_permute_parity.rs"]
mod avx_legacy_permute_parity;
#[path = "avx_logic_parity.rs"]
mod avx_logic_parity;
#[path = "avx_mask_compare_test_parity.rs"]
mod avx_mask_compare_test_parity;
#[path = "avx_masked_moves_parity.rs"]
mod avx_masked_moves_parity;
#[path = "avx_mul_extensions_parity.rs"]
mod avx_mul_extensions_parity;
#[path = "avx_mul_parity.rs"]
mod avx_mul_parity;
#[path = "avx_narrow_moves_parity.rs"]
mod avx_narrow_moves_parity;
#[path = "avx_packed_fp_parity.rs"]
mod avx_packed_fp_parity;
#[path = "avx_packed_fp_unary_parity.rs"]
mod avx_packed_fp_unary_parity;
#[path = "avx_packed_unop_parity.rs"]
mod avx_packed_unop_parity;
#[path = "avx_permute_parity.rs"]
mod avx_permute_parity;
#[path = "avx_rotate_funnel_parity.rs"]
mod avx_rotate_funnel_parity;
#[path = "avx_shuffles_parity.rs"]
mod avx_shuffles_parity;
#[path = "avx_ternary_logic_parity.rs"]
mod avx_ternary_logic_parity;
#[path = "avx_variable_shift_abs_parity.rs"]
mod avx_variable_shift_abs_parity;
#[path = "avx_vnni_parity.rs"]
mod avx_vnni_parity;
#[path = "bit_count_parity.rs"]
mod bit_count_parity;
#[path = "bit_extract_parity.rs"]
mod bit_extract_parity;
#[path = "bit_scan_parity.rs"]
mod bit_scan_parity;
#[path = "blend_sse_parity.rs"]
mod blend_sse_parity;
#[path = "bls_parity.rs"]
mod bls_parity;
#[path = "bmi2_shift_parity.rs"]
mod bmi2_shift_parity;
#[path = "bounded_probe_contract.rs"]
mod bounded_probe_contract;
#[path = "branch_local_explicit_slots.rs"]
mod branch_local_explicit_slots;
#[path = "choices.rs"]
mod choices;
#[path = "comis_parity.rs"]
mod comis_parity;
#[path = "compound_phases.rs"]
mod compound_phases;
#[path = "computed_register.rs"]
mod computed_register;
#[path = "conditional_load.rs"]
mod conditional_load;
#[path = "conditional_move_parity.rs"]
mod conditional_move_parity;
#[path = "conditional_store.rs"]
mod conditional_store;
#[path = "control_flow_parity.rs"]
mod control_flow_parity;
#[path = "control_flow_traps_parity.rs"]
mod control_flow_traps_parity;
#[path = "control_misc_parity.rs"]
mod control_misc_parity;
#[path = "control_traps_parity.rs"]
mod control_traps_parity;
#[path = "crypto_parity.rs"]
mod crypto_parity;
#[path = "decoded_register_and_immediate_contracts.rs"]
mod decoded_register_and_immediate_contracts;
#[path = "division_obligations.rs"]
mod division_obligations;
#[path = "explicit_fp_conversions.rs"]
mod explicit_fp_conversions;
#[path = "explicit_slots.rs"]
mod explicit_slots;
#[path = "explicit_vector_ops.rs"]
mod explicit_vector_ops;
#[path = "extractps_parity.rs"]
mod extractps_parity;
#[path = "faults_and_registers.rs"]
mod faults_and_registers;
#[path = "fence_micro_op.rs"]
mod fence_micro_op;
#[path = "fences_parity.rs"]
mod fences_parity;
#[path = "flag_control_parity.rs"]
mod flag_control_parity;
#[path = "flag_expressions.rs"]
mod flag_expressions;
#[path = "flag_transfer_parity.rs"]
mod flag_transfer_parity;
#[path = "flags_stack_parity.rs"]
mod flags_stack_parity;
#[path = "forms.rs"]
mod forms;
#[path = "fp_binop_ex.rs"]
mod fp_binop_ex;
#[path = "fp_compare.rs"]
mod fp_compare;
#[path = "fp_compare_family_parity.rs"]
mod fp_compare_family_parity;
#[path = "fp_fma.rs"]
mod fp_fma;
#[path = "fp_lane_special_parity.rs"]
mod fp_lane_special_parity;
#[path = "fp_sqrt_parity.rs"]
mod fp_sqrt_parity;
#[path = "fp_unop_and_trunc.rs"]
mod fp_unop_and_trunc;
#[path = "fp_unop_ex.rs"]
mod fp_unop_ex;
#[path = "fragment_dedup.rs"]
mod fragment_dedup;
#[path = "fragment_expansion.rs"]
mod fragment_expansion;
#[path = "generated_arm64_drift.rs"]
mod generated_arm64_drift;
#[path = "generated_module_freshness.rs"]
mod generated_module_freshness;
#[path = "generated_x86_drift.rs"]
mod generated_x86_drift;
#[path = "gfni_parity.rs"]
mod gfni_parity;
#[path = "guarded_memory_contracts.rs"]
mod guarded_memory_contracts;
#[path = "guarded_register_commits.rs"]
mod guarded_register_commits;
#[path = "guest_atomicity.rs"]
mod guest_atomicity;
#[path = "hardware_rng_parity.rs"]
mod hardware_rng_parity;
#[path = "hygienic_fragments.rs"]
mod hygienic_fragments;
#[path = "implicit_state_contracts.rs"]
mod implicit_state_contracts;
#[path = "imports.rs"]
mod imports;
#[path = "integer_arithmetic_parity.rs"]
mod integer_arithmetic_parity;
#[path = "integer_unary_ops.rs"]
mod integer_unary_ops;
#[path = "kshift_parity.rs"]
mod kshift_parity;
#[path = "kunpck_parity.rs"]
mod kunpck_parity;
#[path = "lane_extract_insert_parity.rs"]
mod lane_extract_insert_parity;
#[path = "lane_gpr_insert_parity.rs"]
mod lane_gpr_insert_parity;
#[path = "leave_parity.rs"]
mod leave_parity;
#[path = "mask_micro_ops.rs"]
mod mask_micro_ops;
#[path = "masked_memory_parity.rs"]
mod masked_memory_parity;
#[path = "movbe_parity.rs"]
mod movbe_parity;
#[path = "mulx_adx_parity.rs"]
mod mulx_adx_parity;
#[path = "mxcsr_parity.rs"]
mod mxcsr_parity;
#[path = "nested_static_for.rs"]
mod nested_static_for;
#[path = "opaque_intrinsics.rs"]
mod opaque_intrinsics;
#[path = "opmask_moves_parity.rs"]
mod opmask_moves_parity;
#[path = "opmask_parity.rs"]
mod opmask_parity;
#[path = "opmask_q_parity.rs"]
mod opmask_q_parity;
#[path = "opmask_test_parity.rs"]
mod opmask_test_parity;
#[path = "outer_lane.rs"]
mod outer_lane;
#[path = "pack_sse_parity.rs"]
mod pack_sse_parity;
#[path = "packed_avg_parity.rs"]
mod packed_avg_parity;
#[path = "packed_compare_parity.rs"]
mod packed_compare_parity;
#[path = "packed_conversions_parity.rs"]
mod packed_conversions_parity;
#[path = "packed_extend_sse_parity.rs"]
mod packed_extend_sse_parity;
#[path = "packed_fp_binary_parity.rs"]
mod packed_fp_binary_parity;
#[path = "packed_int_basic_parity.rs"]
mod packed_int_basic_parity;
#[path = "packed_int_sat_parity.rs"]
mod packed_int_sat_parity;
#[path = "packed_logic_parity.rs"]
mod packed_logic_parity;
#[path = "packed_mul_low_parity.rs"]
mod packed_mul_low_parity;
#[path = "packed_mulhi_parity.rs"]
mod packed_mulhi_parity;
#[path = "packed_shift_parity.rs"]
mod packed_shift_parity;
#[path = "packed_special_parity.rs"]
mod packed_special_parity;
#[path = "palignr_parity.rs"]
mod palignr_parity;
#[path = "pcmpstr_parity.rs"]
mod pcmpstr_parity;
#[path = "plain_moves_parity.rs"]
mod plain_moves_parity;
#[path = "polynomial_crypto_parity.rs"]
mod polynomial_crypto_parity;
#[path = "privileged_misc_parity.rs"]
mod privileged_misc_parity;
#[path = "psadbw_parity.rs"]
mod psadbw_parity;
#[path = "pshuf_sse_parity.rs"]
mod pshuf_sse_parity;
#[path = "psign_sse_parity.rs"]
mod psign_sse_parity;
#[path = "ptest_parity.rs"]
mod ptest_parity;
#[path = "punpck_parity.rs"]
mod punpck_parity;
#[path = "register_offsets.rs"]
mod register_offsets;
#[path = "revision.rs"]
mod revision;
#[path = "round_operand.rs"]
mod round_operand;
#[path = "route_kinds.rs"]
mod route_kinds;
#[path = "runtime_rep.rs"]
mod runtime_rep;
#[path = "saturating_binops.rs"]
mod saturating_binops;
#[path = "scalar_conversions.rs"]
mod scalar_conversions;
#[path = "scalar_conversions_parity.rs"]
mod scalar_conversions_parity;
#[path = "scalar_fp_binary_parity.rs"]
mod scalar_fp_binary_parity;
#[path = "scalar_half_moves_parity.rs"]
mod scalar_half_moves_parity;
#[path = "scalar_shifts_bitops_parity.rs"]
mod scalar_shifts_bitops_parity;
#[path = "schematic.rs"]
mod schematic;
#[path = "semantics_conformance.rs"]
mod semantics_conformance;
#[path = "set_iteration.rs"]
mod set_iteration;
#[path = "shuf_fp_parity.rs"]
mod shuf_fp_parity;
#[path = "sign_extend_parity.rs"]
mod sign_extend_parity;
#[path = "signed_literals.rs"]
mod signed_literals;
#[path = "slot_capacity.rs"]
mod slot_capacity;
#[path = "ssse3_packed_arith_special_parity.rs"]
mod ssse3_packed_arith_special_parity;
#[path = "stack_effects.rs"]
mod stack_effects;
#[path = "static_if_meta.rs"]
mod static_if_meta;
#[path = "static_predicates.rs"]
mod static_predicates;
#[path = "string_ops_parity.rs"]
mod string_ops_parity;
#[path = "switch_and_memory_contract.rs"]
mod switch_and_memory_contract;
#[path = "system_memory_parity.rs"]
mod system_memory_parity;
#[path = "system_misc_remaining_parity.rs"]
mod system_misc_remaining_parity;
#[path = "system_state_parity.rs"]
mod system_state_parity;
#[path = "system_transitions_parity.rs"]
mod system_transitions_parity;
#[path = "tbm_parity.rs"]
mod tbm_parity;
#[path = "timestamp_parity.rs"]
mod timestamp_parity;
#[path = "trap_payloads.rs"]
mod trap_payloads;
#[path = "unpack_fp_parity.rs"]
mod unpack_fp_parity;
#[path = "unsigned_dword_fp_conversions_parity.rs"]
mod unsigned_dword_fp_conversions_parity;
#[path = "value_arrays.rs"]
mod value_arrays;
#[path = "vbroadcastss_parity.rs"]
mod vbroadcastss_parity;
#[path = "vec_broadcast.rs"]
mod vec_broadcast;
#[path = "vec_conversions.rs"]
mod vec_conversions;
#[path = "vec_fp_binop.rs"]
mod vec_fp_binop;
#[path = "vec_fp_compare.rs"]
mod vec_fp_compare;
#[path = "vector_broadcast_parity.rs"]
mod vector_broadcast_parity;
#[path = "vector_compare_reduce.rs"]
mod vector_compare_reduce;
#[path = "vector_memory_parity.rs"]
mod vector_memory_parity;
#[path = "vector_ops.rs"]
mod vector_ops;
#[path = "vex_scalar_fp_parity.rs"]
mod vex_scalar_fp_parity;
#[path = "vextract_insert_blocks_parity.rs"]
mod vextract_insert_blocks_parity;
#[path = "virtualization_parity.rs"]
mod virtualization_parity;
#[path = "vm_control.rs"]
mod vm_control;
#[path = "vzero_parity.rs"]
mod vzero_parity;
#[path = "when_guard.rs"]
mod when_guard;
#[path = "wide_fp_conversions_parity.rs"]
mod wide_fp_conversions_parity;
#[path = "wide_mul_binops.rs"]
mod wide_mul_binops;
#[path = "write_hook.rs"]
mod write_hook;
#[path = "x87_projection_parity.rs"]
mod x87_projection_parity;
#[path = "xadd_parity.rs"]
mod xadd_parity;

/// Fails when a `tests/*.rs` file is neither a module of this suite nor its own
/// `[[test]]` target, since `autotests = false` would silently skip it.
#[test]
fn every_test_file_is_built() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let suite = include_str!("suite.rs");
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(root.join("tests")).expect("list tests/") {
        let file = entry.expect("read tests/ entry").file_name();
        let file = file.to_string_lossy();
        if !file.ends_with(".rs") || file == "suite.rs" {
            continue;
        }
        let module = format!("#[path = \"{file}\"]");
        let target = format!("path = \"tests/{file}\"");
        if !suite.contains(&module) && !manifest.contains(&target) {
            missing.push(file.into_owned());
        }
    }
    missing.sort();
    assert!(
        missing.is_empty(),
        "add a `#[path]` module to tests/suite.rs (or a `[[test]]` target to Cargo.toml) for: {missing:?}"
    );
}
